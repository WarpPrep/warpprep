"""Rigid motion in native image space. CUDA is imported at first execution."""
import numpy as np

from ..core.geometry import MotionSeries, SamplingPlan


def _tensor(array, device):
    import torch
    host = np.ascontiguousarray(array, dtype=np.float32)
    if not host.flags.writeable:
        host = host.copy()
    return torch.as_tensor(host, device=device, dtype=torch.float32)


class MotionSession:
    """Hold one precomputed reference for sequential batches on one CUDA stream."""

    def __init__(self, reference_zyx, grid, *, device="cuda", sampling="anatomical", mode="base"):
        if mode not in ("base", "gate"):
            raise ValueError("Mode must be base or gate")
        self.mode = mode
        self.grid = grid
        self.plan = SamplingPlan.prepare(grid, reference_zyx, sampling)
        _ = grid.axes
        import torch
        from ._cuda import CudaSolver
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The motion backend requires CUDA")
        with torch.inference_mode(), torch.cuda.device(self.device):
            ref = _tensor(reference_zyx, self.device)[None] / self.plan.scale
            self.device = ref.device
            self.solver = CudaSolver(ref, grid.spacing, self.plan.phase_xyz)

    def estimate(self, batch_tzyx):
        """Return device vectors and initial-limit flags without copying images to CPU."""
        import torch
        if batch_tzyx.ndim != 4 or batch_tzyx.shape[1:] != self.grid.shape[::-1]:
            raise ValueError("Expected a batch on the reference grid")
        if not np.isfinite(batch_tzyx).all():
            raise ValueError("Nonfinite input frame")
        with torch.inference_mode(), torch.cuda.device(self.device):
            y = _tensor(batch_tzyx, self.device) / self.plan.scale
            v = self.solver(y)
            hit = v[:, :3].norm(dim=1) + 2.84 * v[:, 3:].norm(dim=1) >= 11.1999
            if self.mode == "gate":
                ids = hit.nonzero().flatten()
                if ids.numel():
                    v[ids] = self.solver(y[ids], 100., 8, 4)
            return v, hit


def estimate_motion(data_tzyx, grid, *, reference_index=None, reference_zyx=None,
                    batch=24, sampling="anatomical", mode="base", device="cuda"):
    """Return pull transforms. Without an external reference, use frame 8 by default."""
    if data_tzyx.ndim != 4 or data_tzyx.shape[1:] != grid.shape[::-1] or not len(data_tzyx):
        raise ValueError("Invalid 4D series")
    if not isinstance(batch, int) or batch <= 0 or min(batch, len(data_tzyx)) * np.prod(grid.shape) >= 2**31 - 255:
        raise ValueError("Invalid batch size")
    if reference_zyx is None:
        reference_index = 8 if reference_index is None else reference_index
        if not 0 <= reference_index < len(data_tzyx):
            raise ValueError("Reference index outside series")
        reference_zyx = data_tzyx[reference_index]
    elif reference_index is not None:
        raise ValueError("Provide an external reference or an index, not both")
    session = MotionSession(reference_zyx, grid, sampling=sampling, mode=mode, device=device)
    import torch
    with torch.inference_mode(), torch.cuda.device(session.device):
        pairs = [session.estimate(data_tzyx[k:k + batch]) for k in range(0, len(data_tzyx), batch)]
        vectors, flags = [torch.cat(parts).cpu().numpy() for parts in zip(*pairs)]
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite estimated motion")
    if reference_index is not None:
        vectors[reference_index] = 0
    return MotionSeries.from_vectors(vectors, grid, reference_index, session.plan, flags, mode, "cuda")


def trilinear_preview(source, series, batch=24, device="cuda"):
    """Optional native-grid export. The downstream spatial workflow consumes poses directly."""
    import torch
    import torch.nn.functional as F
    grid = source.grid
    _, z, y, x = source.data.shape
    result = np.empty_like(source.data)
    with torch.inference_mode(), torch.cuda.device(device):
        axes = [torch.arange(n, device=device, dtype=torch.float32) for n in (z, y, x)]
        coords = torch.stack(torch.meshgrid(*axes, indexing="ij")[::-1], -1).reshape(1, -1, 3)
        mid = coords.new_tensor([x - 1, y - 1, z - 1]) * .5
        matrices = np.linalg.inv(grid.affine) @ series.pull_ras @ grid.affine
        for i in range(0, len(result), batch):
            frames = _tensor(source.data[i:i + batch], device)
            t = _tensor(matrices[i:i + batch], device)
            q = coords @ t[:, :3, :3].transpose(1, 2) + t[:, None, :3, 3]
            q = (q / mid - 1.).view(-1, z, y, x, 3)
            out = F.grid_sample(frames[:, None], q, align_corners=True, padding_mode="zeros")
            result[i:i + batch] = out[:, 0].cpu().numpy()
    if series.reference_index is not None:
        result[series.reference_index] = source.data[series.reference_index]
    return result
