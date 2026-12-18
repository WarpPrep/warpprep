"""Both CLI and Python clients go through this entry point."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ..io.nifti import FrameSource
from ..ops.motion import estimate_motion, trilinear_preview


def register(path, output, *, reference=None, reference_index=None, batch=24, mode="base",
             sampling="anatomical", device="cuda", write_corrected=False):
    dest = Path(output)
    if dest.exists():
        raise FileExistsError(dest)
    source = FrameSource.open(path)
    ref = None if reference is None else FrameSource.open(reference, reference=True)
    if ref is not None and not source.grid.matches(ref.grid):
        raise ValueError("External reference must share the native grid")
    result = estimate_motion(
        source.data, source.grid, reference_zyx=None if ref is None else ref.data,
        reference_index=reference_index, mode=mode, sampling=sampling, batch=batch, device=device,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".working-") as tmp:
        stage = Path(tmp)
        result.save(stage / "poses.npz")
        if write_corrected:
            source.save_corrected(stage / "corrected.nii", trilinear_preview(source, result, batch, device))
        import torch
        receipt = dict(
            frames=len(result.pull_ras), backend=result.backend, mode=mode,
            device=torch.cuda.get_device_name(device), torch=str(torch.__version__),
            shape_xyz=source.grid.shape, affine=source.grid.affine.tolist(),
            reference_kind="external" if ref is not None else "frame",
            reference_index=result.reference_index, batch=batch, sampling=sampling,
            phase_xyz=result.sampling.phase_xyz, at_limit=int(result.at_limit.sum()),
            spatial_units=source.image.header.get_xyzt_units()[0], corrected=write_corrected,
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        if dest.exists():
            raise FileExistsError(dest)
        os.rename(stage, dest)
    return result
