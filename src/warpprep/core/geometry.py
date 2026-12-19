"""Arrays use TZYX storage. Geometric points use XYZ in RAS millimeters."""
from dataclasses import dataclass

import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True, eq=False)
class Grid:
    shape: tuple[int, int, int]
    affine: np.ndarray

    def __post_init__(self):
        size = tuple(int(n) for n in self.shape)
        a = np.array(self.affine, dtype=np.float64, copy=True)
        if len(size) != 3 or min(size) <= 0 or tuple(self.shape) != size:
            raise ValueError("Expected a positive XYZ grid")
        if a.shape != (4, 4) or not np.isfinite(a).all() or not np.allclose(a[3], (0, 0, 0, 1)):
            raise ValueError("Invalid affine")
        if np.linalg.matrix_rank(a[:3, :3]) < 3:
            raise ValueError("Singular affine")
        a.flags.writeable = False
        object.__setattr__(self, "shape", size)
        object.__setattr__(self, "affine", a)

    @property
    def spacing(self):
        return np.linalg.norm(self.affine[:3, :3], axis=0)

    @property
    def axes(self):
        axes = self.affine[:3, :3] / self.spacing
        if np.max(np.abs(axes.T @ axes - np.eye(3))) > 1e-5:
            raise ValueError("The rigid solver requires orthogonal voxel axes")
        return axes

    @property
    def center(self):
        return self.affine[:3, :3] @ ((np.array(self.shape) - 1) / 2) + self.affine[:3, 3]

    def matches(self, other):
        return self.shape == other.shape and np.allclose(self.affine, other.affine, rtol=0, atol=1e-5)


@dataclass(frozen=True)
class SamplingPlan:
    name: str
    phase_xyz: tuple[int, int, int]
    scale: float

    @classmethod
    def prepare(cls, grid, reference_zyx, name="anatomical"):
        if reference_zyx.shape != grid.shape[::-1] or min(grid.shape) < 15:
            raise ValueError("Reference grid mismatch or insufficient spatial support")
        if not np.isfinite(reference_zyx).all():
            raise ValueError("Nonfinite reference")
        if name not in ("anatomical", "stored"):
            raise ValueError("Sampling must be anatomical or stored")
        # Anchor every other sample to the same LAS end of each physical axis.
        orientation = nib.orientations.io_orientation(grid.affine)
        phase = tuple(
            (n - 1) % 2 if name == "anatomical" and d != (-1 if axis == 0 else 1) else 0
            for n, (axis, d) in zip(grid.shape, orientation)
        )
        # Specify interpolation precision across NumPy versions.
        samples = reference_zyx[tuple(slice(p, None, 2) for p in phase[::-1])]
        scale = float(np.percentile(np.asarray(samples, dtype=np.float64), 99.5))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid reference intensity scale")
        return cls(name, phase, scale)


@dataclass(frozen=True, eq=False)
class MotionSeries:
    """Each pull_ras maps reference RAS points to moving RAS points."""
    pull_ras: np.ndarray
    center_ras: np.ndarray
    reference_index: int | None
    sampling: SamplingPlan
    at_limit: np.ndarray
    mode: str
    backend: str

    def __post_init__(self):
        t = self.pull_ras
        if t.ndim != 3 or t.shape[1:] != (4, 4) or not len(t):
            raise ValueError("Expected one 4x4 transform per frame")
        if self.at_limit.shape != (len(t),) or not np.isfinite(t).all():
            raise ValueError("Invalid motion data")
        if not np.allclose(t[:, 3], (0, 0, 0, 1), rtol=0, atol=1e-10):
            raise ValueError("Invalid homogeneous matrix")
        rot = t[:, :3, :3]
        if np.max(np.abs(rot.transpose(0, 2, 1) @ rot - np.eye(3))) > 3e-5 or (np.linalg.det(rot) < 0).any():
            raise ValueError("Expected rigid rotations")
        if self.reference_index is not None:
            if not 0 <= self.reference_index < len(t) or not np.allclose(
                t[self.reference_index], np.eye(4), rtol=0, atol=1e-10
            ):
                raise ValueError("Internal reference must be identity")

    @classmethod
    def from_vectors(cls, vectors, grid, reference_index, sampling, flags, mode, backend):
        vectors = np.asarray(vectors, dtype=np.float64)
        axes = grid.axes
        # Use a full basis change even for an affine containing a reflection.
        r = axes @ Rotation.from_rotvec(vectors[:, 3:] / 50.0).as_matrix() @ axes.T
        t = vectors[:, :3] @ axes.T
        center = grid.center
        matrices = np.broadcast_to(np.eye(4), (len(r), 4, 4)).copy()
        matrices[:, :3, :3] = r
        matrices[:, :3, 3] = t + center - r @ center
        if reference_index is not None:
            matrices[reference_index] = np.eye(4)
        return cls(matrices, center, reference_index, sampling, flags, mode, backend)

    def save(self, dest):
        np.savez(
            dest, pull_ras=self.pull_ras, center_ras=self.center_ras,
            frame=np.arange(len(self.pull_ras)), reference0=-1 if self.reference_index is None else self.reference_index,
            sampling=self.sampling.name, phase_xyz=self.sampling.phase_xyz, scale=self.sampling.scale,
            at_limit=self.at_limit, mode=self.mode, backend=self.backend,
            direction="reference_to_moving", coordinate_system="RAS_mm",
        )
