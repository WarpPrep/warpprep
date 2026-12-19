"""Sparse checks of source sampling locations for an existing pull plan."""

from collections.abc import Iterator

import numpy as np

from ..core.geometry import Grid
from .resample import PullSeries


def _indices(values, shape, label):
    a = np.asarray(values)
    if (a.ndim != 2 or a.shape[1] != len(shape) or not len(a)
            or a.dtype.kind not in "iu" or np.any(a < 0) or np.any(a >= shape)):
        raise ValueError(f"Expected in-bounds integer {label}")
    return a.astype(np.intp, copy=True)


def probe_locations(
    plan: PullSeries,
    source: Grid,
    flips: tuple[int, ...],
    sites: np.ndarray,
    frames: np.ndarray,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield frame number and source RAS-mm locations at target voxel centers.

    Pass the original source grid and the exact axis flips returned with
    the prepared plan. Sites are integer XYZ target indices shaped (N, 3).
    Frames are a one-dimensional integer sequence. Preserve request order
    and repetitions. Do not clip out-of-field source locations.

    This uses the CPU composition arithmetic and reads no image intensities.
    A matching probe cannot establish the correctness of interpolation,
    Jacobian intensity modulation, provenance, or unexamined sites.
    """
    idx = _indices(sites, plan.field_hz.shape, "target sites")
    stamps = np.asarray(frames)
    if stamps.ndim != 1:
        raise ValueError("Expected a one-dimensional frame sequence")
    ids = _indices(stamps[:, None], (len(plan.poses),), "frame numbers")[:, 0]
    axes = tuple(flips)
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
           or i < 0 or i > 2 for i in axes) or len(set(axes)) != len(axes):
        raise ValueError("Source flips must be distinct XYZ axis indices")

    # Gather only requested sites and share the static terms across frames.
    selected = tuple(idx.T)
    fixed = plan.coordinates[(slice(None), *selected)]
    shift = plan.field_hz[selected] * plan.readout
    for frame in ids:
        vox = plan._compose(np, fixed, plan.poses, shift, frame)
        for axis in axes:
            vox[axis] = source.shape[axis] - 1 - vox[axis]
        ras = vox.T @ source.affine[:3, :3].T + source.affine[:3, 3]
        if not np.isfinite(ras).all():
            raise ValueError("Nonfinite source position")
        yield int(frame), ras
