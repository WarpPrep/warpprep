"""Differentiable 3D pull maps for research. Requires the optional torch dependency.

Scalar arrays are XYZ and vector arrays are XYZ by three, with physical RAS-mm
components. Torch's last grid dimension indexes width, height, then depth.
"""

from operator import index

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import Grid


def _check(values, grid, channels=()):
    if not isinstance(grid, Grid) or min(grid.shape) < 2:
        raise ValueError("Expected a 3D grid with at least two samples per axis")
    if tuple(values.shape) != grid.shape + channels:
        raise ValueError("Incorrect scalar or vector layout for this grid")
    if values.dtype not in (torch.float32, torch.float64):
        raise TypeError("Use real float32 or float64 tensors")


def _affine(values, matrix):
    return values @ matrix[:3, :3].T + matrix[:3, 3]


def _base(values, grid):
    axes = [torch.arange(k, device=values.device, dtype=values.dtype) for k in grid.shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)


def _interpolate(volume, locations):
    # Location indices are XYZ in the array's voxel basis, including oblique grids.
    scale = locations.new_tensor([2. / (n - 1) for n in volume.shape[:3]])
    normalized = (locations * scale - 1).flip(-1)
    result = F.grid_sample(volume.movedim(-1, 0)[None], normalized[None],
                           mode="bilinear", padding_mode="zeros", align_corners=True)
    return result[0].movedim(0, -1)


def _matrix(affine):
    m = np.asarray(affine, dtype=np.float64)
    if (m.shape != (4, 4) or not np.isfinite(m).all()
            or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-12, rtol=0.)
            or np.linalg.matrix_rank(m[:3, :3]) != 3):
        raise ValueError("Expected an invertible homogeneous map")
    return m


class Pull:
    """Precompute output grid points in the input voxel basis.

    For T(x) = A(x + d(x)), A maps the output space to the input space.
    The optional d has output-space RAS components in mm. The interpolation
    uses zero extension outside the input lattice. Points close to its faces
    can include fractional contributions from samples inside. Use support()
    to identify points inside the closed lattice, without partial padding.
    """

    def __init__(self, source, target, affine, *, device="cpu", dtype=torch.float64):
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("Use float32 or float64")
        for grid in (source, target):
            if not isinstance(grid, Grid) or min(grid.shape) < 2:
                raise ValueError("3D grids must have at least two samples per axis")
        self.source = source
        self.target = target
        transform = np.linalg.solve(source.affine, _matrix(affine))
        self.basis = torch.tensor(transform[:3, :3], device=device, dtype=dtype)
        index_map = self.basis.new_tensor(transform @ target.affine)
        self.base = _affine(_base(index_map, target), index_map)

    def _match(self, x, grid, channels):
        _check(x, grid, channels)
        if (x.device, x.dtype) != (self.base.device, self.base.dtype):
            raise ValueError("Use the device and precision of the pull plan")

    def locations(self, shift=None):
        if shift is None:
            return self.base
        self._match(shift, self.target, (3,))
        return self.base + shift @ self.basis.T

    def support(self, shift=None):
        p = self.locations(shift)
        return ((p >= 0.) & (p <= p.new_tensor(self.source.shape) - 1.)).all(dim=-1)

    def __call__(self, values, shift=None, *, padding="zeros"):
        """Sample scalars or vectors without changing their units.

        'zeros' extends the grid with zero samples before interpolation.
        'half_voxel' replicates border values within [-.5, size-.5)
        and returns zero beyond. Use the latter when matching ITK linear
        interpolation with default pixel value zero.
        """
        scalar = values.ndim == 3
        self._match(values, self.source, () if scalar else (3,))
        p = self.locations(shift)
        volume = values[..., None] if scalar else values
        if padding == "zeros":
            result = _interpolate(volume, p)
        elif padding == "half_voxel":
            size = p.new_tensor(self.source.shape)
            valid = ((p >= -.5) & (p < size - .5)).all(dim=-1)
            clamped = torch.minimum(p.clamp_min(0.), size - 1.)
            result = _interpolate(volume, clamped) * valid[..., None]
        else:
            raise ValueError("Choose zeros or half_voxel padding")
        return result[..., 0] if scalar else result


def exponentiate(velocity, grid, *, steps=5, time=1.):
    """Scale and square a stationary velocity on its own grid.

    Return the displacement, in RAS mm. Pass negative time to integrate
    the reverse flow. Interpolation and discretization limit inverse
    consistency. Check numerical round trips and determinants separately.
    Input values must be finite. Torch CUDA backward may be nondeterministic.
    """
    _check(velocity, grid, (3,))
    if isinstance(steps, (bool, np.bool_)) or not 0 <= index(steps) <= 20:
        raise ValueError("Choose an integer number of squarings between 0 and 20")
    if not np.isfinite(float(time)):
        raise ValueError("Expected a finite time")
    displacement = velocity * (float(time) / (2 ** index(steps)))
    if steps:
        base = _base(velocity, grid)
        inv = velocity.new_tensor(np.linalg.inv(grid.affine[:3, :3]))
        for _ in range(steps):
            sampled = _interpolate(displacement, base + displacement @ inv.T)
            displacement = displacement + sampled
    return displacement
