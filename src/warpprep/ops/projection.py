"""Experimental fixed-geometry projection of volume series to surface vertices.

An external sampler must perform trilinear interpolation with fixed coordinates.
Its input and output axes, hemisphere, vertex order, registration and geometry
must be independently verified. No registration or anatomical inference here.
"""

from copy import copy

import numpy as np
from scipy.sparse import csr_matrix

from ..core.geometry import Grid


def probe_frames(grid: Grid, *, signed_neighbors: bool = True) -> np.ndarray:
    """Return TZYX volumes encoding constant, centered XYZ and corner weights.

    Six extra parity channels distinguish the two sides of an integer site
    when a float32 coordinate ramp rounds away a small offset. Set
    signed_neighbors=False for the original 12-channel probe, which
    rejects such ambiguity instead.
    """
    nx, ny, nz = grid.shape
    if min(grid.shape) < 2:
        raise ValueError("Trilinear projection requires at least two sites per axis")
    z, y, x = np.ogrid[:nz, :ny, :nx]
    out = np.empty((18 if signed_neighbors else 12, nz, ny, nx), dtype=np.float32)
    out[0] = 1
    for k, axis in enumerate((x, y, z)):
        out[k + 1] = axis - grid.shape[k] // 2
        if signed_neighbors:
            # Each parity alternates sign at successive sites two voxels
            # apart. The two possible neighbours thus have opposite signs.
            sign = 1 - (axis & 2)
            for parity in (0, 1):
                out[12 + 2*k + parity] = np.where((axis & 1) == parity, sign, 0)
    code = (x & 1) + 2 * (y & 1) + 4 * (z & 1)
    for j in range(8):
        out[4 + j] = code == j
    return out


def _decode(grid, probes):
    """Recover one trilinear stencil per vertex. Reject missing support."""
    a = np.asarray(probes)
    if (a.ndim != 2 or a.shape[1] not in (12, 18) or not len(a)
            or a.dtype.kind != "f" or not np.isfinite(a).all()):
        raise ValueError("Expected finite floating arrays of shape (vertices, 12 or 18)")
    a = a.astype(np.float64, copy=False)
    shape = np.asarray(grid.shape)
    loc = a[:, 1:4] + shape // 2
    w = a[:, 4:12]
    tol = 1e-5
    if (np.max(np.abs(a[:, 0] - 1)) > tol or np.min(w) < 0
            or np.max(np.abs(w.sum(axis=1) - 1)) > tol):
        raise ValueError("Incomplete or negative interpolation weights")
    if (min(shape) < 2 or (loc < 0).any() or (loc > shape - 1).any()):
        raise ValueError("Sample outside source grid")
    # Each pair of consecutive indices contains one odd and one even site.
    # At integer positions a zero-mass neighbour is arbitrary. Clamp the
    # *cell origin* to the last complete cell, never the sample coordinate.
    low = np.minimum(np.floor(loc).astype(np.intp), shape - 2)
    weights = w / w.sum(axis=1, keepdims=True)
    bits = (np.arange(8)[:, None] >> np.arange(3)) & 1
    signed = a.shape[1] == 18
    if signed:
        phases = a[:, 12:].reshape(-1, 3, 2)
        nearest = np.rint(loc).astype(np.intp)
        other = (nearest + 1) & 1
        signal = np.take_along_axis(phases, other[..., None], axis=2)[..., 0]
        right_sign = 1 - ((nearest + 1) & 2)
        left = signal * right_sign < 0
        low = np.clip(nearest - left, 0, shape - 2)
        for axis in range(3):
            for parity in (0, 1):
                index = low[:, axis] + ((low[:, axis] ^ parity) & 1)
                mass = w[:, bits[:, axis] == parity].sum(axis=1)
                signal = phases[:, axis, parity]
                predicted = mass * (1 - (index & 2))
                if ((signal * predicted <= 0) & (mass > 0)).any() or (
                        np.abs(signal - predicted) > tol).any():
                    raise ValueError("Inconsistent signed neighbour channels")
    indices = np.empty((len(w), 8), dtype=np.intp)
    recon = np.zeros_like(loc)
    for j, parity in enumerate(bits):
        corner = low + ((low ^ parity) & 1)
        ambiguous = (loc == np.rint(loc)) & (corner != loc)
        if not signed and (ambiguous & (w[:, j, None] > 0)).any():
            raise ValueError("Ambiguous stencil at a rounded integer coordinate")
        recon += weights[:, j, None] * corner
        indices[:, j] = np.ravel_multi_index(corner.T, grid.shape, order="F")
    if np.max(np.abs(recon - loc)) > tol:
        raise ValueError("Coordinate ramps disagree with corner weights")
    # A mixture of different cells can reproduce the first moments. Check
    # all eight products, rejecting nonseparable interpolation as well.
    frac = recon - low
    for j, parity in enumerate(bits):
        high = ((low ^ parity) & 1).astype(bool)
        product = np.where(high, frac, 1 - frac).prod(axis=1)
        if np.max(np.abs(product - weights[:, j])) > tol:
            raise ValueError("Non-trilinear corner pattern")
    return indices, w.copy()


def projection_matrix(grid: Grid, samples) -> csr_matrix:
    """Average the measured stencils across equally weighted sampling depths.

    Pass one (vertices, channels) array per depth, produced by projecting each
    probe frame *separately*. Averaged probes do not identify the individual
    stencils. Returns a V by (Z*Y*X) CSR matrix. Rebuild for every change to
    geometry, transform, sampling settings, mask, order or sampler build.
    """
    rows, values = [], []
    channels = None
    for depth in samples:
        indices, w = _decode(grid, depth)
        if channels is not None and np.shape(depth)[1] != channels:
            raise ValueError("Inconsistent probe channel count")
        channels = np.shape(depth)[1]
        if rows and len(indices) != len(rows[0]):
            raise ValueError("Different vertex counts between sampling depths")
        rows.append(indices)
        values.append(w)
    if not rows:
        raise ValueError("At least one depth is required")
    n = len(rows[0])
    step = 8 * len(rows)
    data = np.concatenate(values, axis=1).ravel() / len(rows)
    cols = np.concatenate(rows, axis=1).ravel()
    ptr = np.arange(n + 1, dtype=np.int64) * step
    matrix = csr_matrix((data, cols, ptr), shape=(n, int(np.prod(grid.shape))))
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    return matrix


def project_series(grid: Grid, matrix: csr_matrix, data: np.ndarray) -> np.ndarray:
    """Apply a trusted projection to TZYX frames and return float32 (T, V).

    Pass blocks of frames to bound memory. The caller checks provenance,
    including the affine and the ordering of vertices, before each reuse.
    """
    x = np.asarray(data)
    if (x.ndim != 4 or not len(x) or x.shape[1:] != grid.shape[::-1]
            or x.dtype.kind not in "iuf" or not np.isfinite(x).all()):
        raise ValueError("Expected finite TZYX source frames")
    if (not isinstance(matrix, csr_matrix) or not matrix.shape[0]
            or matrix.shape[1] != int(np.prod(grid.shape))
            or matrix.dtype.kind != "f"):
        raise ValueError("Incompatible projection matrix")
    # SciPy may rewrite index arrays during validation. Leave shared plans alone.
    matrix = copy(matrix)
    matrix.check_format(full_check=True)
    if (not np.isfinite(matrix.data).all() or np.any(matrix.data < 0)
            or np.max(np.abs(matrix.sum(axis=1).A1 - 1)) > 1e-5):
        raise ValueError("Invalid projection weights")
    frames = np.ascontiguousarray(x.reshape(len(x), -1).T, dtype=np.float64)
    y = (matrix @ frames).astype(np.float32).T.copy()
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite projection")
    return y
