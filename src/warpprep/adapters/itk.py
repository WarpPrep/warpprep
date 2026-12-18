"""Rigid RAS pull matrices to an ITK transform list, preserving frame order."""

from pathlib import Path

import numpy as np


def validate_pulls(matrices, frame_ids, count):
    """Reject an incorrect time axis or a non-rigid series before export."""
    p = np.asarray(matrices, dtype=np.float64)
    if count <= 0 or p.shape != (count, 4, 4) or not np.isfinite(p).all():
        raise ValueError("Expected a finite 4x4 matrix for every frame")
    if not np.array_equal(frame_ids, np.arange(count)):
        raise ValueError("Frames must occur once each in acquisition order")
    if not np.allclose(p[:, 3, :], [0., 0., 0., 1.], atol=1e-10, rtol=0):
        raise ValueError("Invalid homogeneous matrix")
    r = p[:, :3, :3]
    if np.max(abs(r.transpose(0, 2, 1) @ r - np.eye(3))) > 3e-5 or (np.linalg.det(r) < 0).any():
        raise ValueError("Expected proper rotations")
    return p


def serialize_pulls(pose_path, destination, frame_count, grid, *, external_reference=True):
    """Write ITK LPS parameters. Matrices already map fixed points to moving points."""
    from nitransforms.io.itk import ITKLinearTransformArray

    with np.load(pose_path, allow_pickle=False) as z:
        if str(z["direction"]) != "reference_to_moving" or str(z["coordinate_system"]) != "RAS_mm":
            raise ValueError("Unexpected coordinate system or direction")
        if external_reference and int(z["reference0"]) != -1:
            raise ValueError("An explicitly supplied reference is required")
        if not np.allclose(z["center_ras"], grid.center, rtol=0, atol=1e-5):
            raise ValueError("Incorrect field-of-view center")
        p = validate_pulls(z["pull_ras"], z["frame"], frame_count)
    dest = Path(destination)
    if dest.exists():
        raise FileExistsError(dest)
    ITKLinearTransformArray.from_ras(p).to_filename(dest)
    saved = ITKLinearTransformArray.from_filename(dest).to_ras()
    corners = np.array(np.meshgrid(*[(0, s - 1) for s in grid.shape])).reshape(3, -1)
    ras = grid.affine[:3, :3] @ corners + grid.affine[:3, 3, None]
    if saved.shape != p.shape:
        raise ValueError("Incorrect serialized transform count")
    diff = saved - p
    error = np.linalg.norm(diff[:, :3, :3] @ ras + diff[:, :3, 3, None], axis=1)
    if not np.isfinite(error).all() or error.max() > .01:
        raise ValueError("Transform serialization exceeds 0.01 mm at a grid corner")
    return float(error.max())
