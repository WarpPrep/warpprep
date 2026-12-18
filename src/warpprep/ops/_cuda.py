"""Per-reference CUDA state. All scratch buffers belong to a single stream."""
import ctypes as C
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F


@lru_cache
def _native():
    path = Path(__file__).with_name("_geometry.so")
    if not path.is_file():
        raise RuntimeError("CUDA kernel missing. Build with WARPPREP_CUDA=1")
    lib = C.CDLL(str(path))
    lib.geo.argtypes = [C.c_void_p] * 8 + [C.c_int] * 8 + [C.c_float] * 4 + [C.c_void_p]
    lib.geo.restype = C.c_int
    return lib


class CudaSolver:
    def __init__(self, reference, spacing, phase):
        x = reference
        if not x.is_cuda or x.dtype != torch.float32 or x.ndim != 4 or x.size(0) != 1:
            raise ValueError("Expected CUDA float32 reference of shape (1, Z, Y, X)")
        if min(x.shape[1:]) < 15 or x.numel() >= 2**31 - 255:
            raise ValueError("Unsupported reference size")
        if torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("Disable TF32 matmul for reproducible reference preparation")
        self.lib = _native()
        self.stream = torch.cuda.current_stream(x.device)
        self.shape = tuple(x.shape[1:])
        self.spacing = tuple(float(s) for s in spacing)
        step = x.new_tensor(self.spacing)
        center = (x.new_tensor(self.shape[::-1]) - 1) * 0.5
        axes = [torch.arange(6 + p, n - 6, 2, device=x.device) for p, n in zip(phase[::-1], self.shape)]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij")[::-1], -1).reshape(-1, 3)
        idx = (grid[:, 2] * self.shape[1] + grid[:, 1]) * self.shape[2] + grid[:, 0]
        position = (grid - center) * step / 50.
        self.cache = []
        coarse = F.avg_pool3d(x[:, None], 5, 1, 2, count_include_pad=False)[:, 0]
        for image in (coarse, x):
            flat = image.reshape(-1)
            target = flat[idx]
            strides = (1, self.shape[-1], self.shape[-1] * self.shape[-2])
            grad = torch.stack([flat[idx + k] - flat[idx - k] for k in strides], -1) / (step * 2)
            jac = torch.cat([grad, torch.cross(position, grad, dim=-1)], 1)[None]
            weight = (target > .18).float()
            a = jac.transpose(1, 2) * weight[None, None]
            h = a @ jac
            eps = .001 * h.diagonal(dim1=-2, dim2=-1).mean(1) + 1e-5
            h = h + torch.diag_embed(eps[:, None].expand(-1, 6))
            gain, info = torch.linalg.solve_ex(h, a)
            take = weight.nonzero().flatten()
            if take.numel() < 6 or info.item() or not torch.isfinite(gain).all():
                raise ValueError("Insufficient or invalid reference support")
            self.cache.append(torch.cat([grid[take].T, target[take][None], gain[0, :, take]], 0).contiguous())
        self.buffer = None

    def __call__(self, y, budget=11.2, coarse=2, fine=2):
        b, d, h, w = y.shape
        if (tuple(y.shape[1:]) != self.shape or not y.is_contiguous()
                or y.dtype != torch.float32 or y.device != self.cache[0].device
                or torch.cuda.current_stream(y.device) != self.stream
                or not 0 < b <= 65535 or y.numel() >= 2**31 - 255):
            raise ValueError("Invalid shape, batch, type, device, or stream")
        n, m = [a.size(1) for a in self.cache]
        if self.buffer is None or len(self.buffer[0]) < b:
            self.buffer = [torch.empty_like(y), torch.empty_like(y), y.new_empty(b, 12),
                           y.new_empty(b, 6, (max(n, m) + 127) // 128)]
        tmp, sm, transform, parts = self.buffer
        result = y.new_empty(b, 6)
        pointers = [t.data_ptr() for t in (y, *self.cache, tmp, sm, result, transform, parts)]
        err = self.lib.geo(*pointers, b, d, h, w, n, m, coarse, fine, *self.spacing,
                           budget, self.stream.cuda_stream)
        if err:
            raise RuntimeError(f"CUDA geometry call failed with status {err}")
        return result
