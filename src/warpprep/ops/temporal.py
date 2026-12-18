"""Cross-batch motion and intensity differences, with explicit time indices."""

import numpy as np


class TemporalDifferences:
    """FD in mm and RMS change in input intensity units. No DVARS standardization."""

    def __init__(self, mask, *, radius=50.0):
        self.mask = np.asarray(mask, dtype=bool).copy()
        if (self.mask.ndim != 3 or not self.mask.any()
                or not np.isfinite(radius) or radius <= 0):
            raise ValueError("Require a nonempty 3D mask and positive radius")
        self.scale = np.array([1.0]*3 + [float(radius)]*3)
        self.index = 0
        self.motion = None
        self.last = None

    def add(self, index, volume, motion):
        """Use translations in mm followed by rotations in radians."""
        if index != self.index or volume.shape != self.mask.shape:
            raise ValueError("Expected next frame in the same reference grid")
        values = np.asarray(volume[self.mask], dtype=np.float64)
        pose = np.asarray(motion, dtype=np.float64)
        if pose.shape != (6,) or not np.isfinite(pose).all() or not np.isfinite(values).all():
            raise ValueError("Invalid motion or masked values")
        fd, change = np.nan, np.nan
        if self.last is not None:
            fd = float(np.abs((pose-self.motion)*self.scale).sum())
            change = float(np.sqrt(np.mean((values-self.last)**2)))
        self.last, self.motion = values, pose.copy()
        self.index += 1
        return fd, change
