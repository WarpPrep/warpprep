"""Dense RAS-mm sampling maps. Directions are explicit and inverses are separate inputs."""
from dataclasses import dataclass

import nibabel as nb
import numpy as np
from scipy.ndimage import map_coordinates

from .geometry import Grid


@dataclass
class Displacement:
    domain: Grid
    values: np.ndarray
    source_space: str
    target_space: str

    @classmethod
    def load(cls, path, *, source_space, target_space, convention="RAS"):
        image = nb.load(path)
        v = image.get_fdata(dtype=np.float32, caching="unchanged")
        if v.ndim == 5 and v.shape[-2] == 1:
            v = v[..., 0, :]
        if convention == "LPS":
            v = v * np.array([-1, -1, 1], dtype=np.float32)
        elif convention != "RAS":
            raise ValueError("Specify RAS or LPS vector components")
        return cls(Grid(v.shape[:3], image.affine), v, source_space, target_space)

    def __post_init__(self):
        if not self.source_space or not self.target_space:
            raise ValueError("Both spaces are required")
        if self.values.shape != (*self.domain.shape, 3) or not np.isfinite(self.values).all():
            raise ValueError("Expected one finite displacement vector per grid point")

    def apply(self, points, *, interpolation="linear_displacement"):
        """Map in-domain RAS points using the declared field sampling convention.

        Linear sampling interpolates displacement components before adding them
        to each point. Cubic sampling interpolates absolute RAS coordinates.
        The latter requires one additional scalar grid plus spline workspace.
        """
        if interpolation not in ("linear_displacement", "cubic_coordinates"):
            raise ValueError("Unknown field sampling convention")
        p = np.asarray(points, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError("Expected finite RAS points of shape (N, 3)")
        ijk = nb.affines.apply_affine(np.linalg.inv(self.domain.affine), p)
        if np.any(ijk < -1e-6) or np.any(ijk > np.array(self.domain.shape)-1+1e-6):
            raise ValueError("Point outside the field domain")
        if interpolation == "cubic_coordinates":
            # Allow only the same roundoff at the domain edge as the linear path.
            ijk = np.clip(ijk, 0, np.asarray(self.domain.shape) - 1)
            result = np.empty_like(p)
            axes = np.ogrid[tuple(slice(n) for n in self.domain.shape)]
            for component, row in enumerate(self.domain.affine[:3]):
                absolute = self.values[..., component].astype(np.float64, copy=True)
                absolute += row[3]
                for scale, axis in zip(row[:3], axes):
                    absolute += scale * axis
                result[:, component] = map_coordinates(
                    absolute, ijk.T, order=3, mode="constant", cval=np.nan, prefilter=True
                )
            if not np.isfinite(result).all():
                raise ValueError("Nonfinite cubic field output")
            return result
        shift = np.column_stack([
            map_coordinates(v, ijk.T, order=1, mode="nearest")
            for v in np.moveaxis(self.values, -1, 0)
        ])
        return p + shift

    def roundtrip_error(self, reverse, points):
        if (self.source_space, self.target_space) != (reverse.target_space, reverse.source_space):
            raise ValueError("Reverse field has incompatible spaces")
        return np.linalg.norm(reverse.apply(self.apply(points)) - points, axis=1)

    def jacobian(self, block=8):
        """det(I + d displacement/d physical RAS); one-slice halos cross slab edges."""
        if block < 1 or min(self.domain.shape) < 2:
            raise ValueError("Need at least two voxels per axis")
        inv = np.linalg.inv(self.domain.affine[:3, :3])
        n = self.domain.shape[0]
        output = np.empty(self.domain.shape, dtype=np.float32)
        for a in range(0, n, block):
            b = min(a+block, n)
            lo, hi = max(0, a-1), min(b+1, n)
            slab = self.values[lo:hi].astype(np.float64)
            gradients = np.stack(np.gradient(slab, axis=(0, 1, 2)), axis=-1)
            jac = gradients[a-lo:b-lo] @ inv + np.eye(3)
            output[a:b] = np.linalg.det(jac)
        return output
