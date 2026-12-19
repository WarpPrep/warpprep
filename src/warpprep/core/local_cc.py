"""CPU reference for an image-space objective and both intensity derivatives."""

from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.ndimage import correlate1d


@dataclass
class LocalCorrelation:
    """Squared scores and derivatives of the sum over all overlapping windows."""

    scores: np.ndarray
    fixed_gradient: np.ndarray
    moving_gradient: np.ndarray
    active: np.ndarray
    evaluated_shape: tuple[int, int, int]
    recentered: int


def _extent(x, radius):
    """A center needs one halo, all samples for those centers need a second."""
    box = []
    for axis, length in enumerate(x.shape):
        other = tuple(k for k in range(3) if k != axis)
        nz = np.flatnonzero(np.any(x, axis=other))
        if not nz.size:
            return None
        box.append(slice(max(0, nz[0] - 2 * radius), min(length, nz[-1] + 2 * radius + 1)))
    return tuple(box)


def _box(x, radii):
    # Centered windows truncated at image edges give a symmetric sum operator.
    # Local sums avoid subtraction of large, unrelated prefix values.
    for axis, r in enumerate(radii):
        if r:
            x = correlate1d(x, np.ones(2 * r + 1), axis=axis, mode="constant", cval=0.)
    return x


def _counts(shape, radii):
    n = np.ones(shape, dtype=np.float64)
    for k, (length, r) in enumerate(zip(shape, radii)):
        pos = np.arange(length)
        width = np.minimum(length, pos + r + 1) - np.maximum(0, pos - r)
        n *= width.reshape(tuple(length if i == k else 1 for i in range(3)))
    return n


def _recenter(x, y, radii, mask, vectors):
    """Re-evaluate ill-conditioned moments on bounded batches of actual samples."""
    mx, my, a, b, c = vectors
    centers = np.column_stack(np.nonzero(mask))
    if not len(centers):
        return 0
    shape = np.asarray(x.shape)
    offsets = [np.arange(-r, r + 1) for r in radii]
    batch = max(1, 524288 // int(np.prod([len(t) for t in offsets])))
    for start in range(0, len(centers), batch):
        loc = centers[start:start + batch]
        indices = []
        keep = True
        for axis, delta in enumerate(offsets):
            ids = loc[:, axis, None] + delta
            ids = ids.reshape((len(loc),) + tuple(len(delta) if j == axis else 1 for j in range(3)))
            keep = keep & (ids >= 0) & (ids < shape[axis])
            indices.append(np.clip(ids, 0, shape[axis] - 1))
        dst = tuple(loc.T)
        support = keep.reshape(len(loc), -1)

        def centered(v, mean):
            patches = v[tuple(indices)].reshape(len(loc), -1)
            means = np.mean(patches, axis=1, where=support)
            mean[dst] = means
            patches -= means[:, None]
            patches[~support] = 0.
            return patches

        u = centered(x, mx)
        v = centered(y, my)
        a[dst] = np.einsum('ij,ij->i', u, u)
        b[dst] = np.einsum('ij,ij->i', v, v)
        c[dst] = np.einsum('ij,ij->i', u, v)
    return len(centers)


def local_squared_correlation(fixed, moving, *, radius=4, bounded=False):
    """Return local squared Pearson scores and the two gradients of their sum.

    Inputs are co-gridded, finite real 3D arrays with absolute values <= 1.
    Scale intensities before calling. Values outside the image are excluded.
    A population variance <= 1e-10 on either side disables that window.
    Gradients hold the active set fixed and include contributions from every
    overlapping window. No spatial transform or interpolation is applied.

    With bounded=True the current fixed image defines a conservative work
    region. Recompute the region after any change to that image. The returned
    arrays always cover the original grid.
    """
    if isinstance(radius, (bool, np.bool_)) or index(radius) < 1:
        raise ValueError("radius must be a positive integer")
    full = np.asarray(fixed)
    other = np.asarray(moving)
    if full.ndim != 3 or full.shape != other.shape or full.size == 0:
        raise ValueError("expected matching nonempty 3D arrays")
    for v in (full, other):
        if v.dtype.kind not in "fiu" or not np.isfinite(v).all():
            raise ValueError("expected finite real intensities")
        if v.min() < -1 or v.max() > 1:
            raise ValueError("scale intensities to [-1, 1] before evaluation")
    r = min(index(radius), max(full.shape))
    shape = full.shape
    region = _extent(full, r) if bounded else np.s_[:, :, :]
    if region is None:
        return LocalCorrelation(*(np.zeros(shape) for _ in range(3)),
                                np.zeros(shape, dtype=bool), (0, 0, 0), 0)
    x = np.asarray(full[region], dtype=np.float64)
    y = np.asarray(other[region], dtype=np.float64)
    radii = tuple(min(r, k - 1) for k in x.shape)

    def window(v):
        return _box(v, radii)

    n = _counts(x.shape, radii)
    mx = window(x) / n
    my = window(y) / n
    a = window(x * x) - n * mx * mx
    b = window(y * y) - n * my * my
    c = window(x * y) - n * mx * my
    small = np.minimum(a, b)
    rescue = (small >= 5e-11 * n) & (small <= 1e-8 * n)
    recentered = _recenter(x, y, radii, rescue, (mx, my, a, b, c))
    active = (a > 1e-10 * n) & (b > 1e-10 * n)
    del n, small, rescue
    q = np.divide(c, a * b, out=np.zeros_like(c), where=active)
    scores = c * q
    alpha = 2 * q
    del q, c
    # A window contributes alpha*(y - my) + beta_x*(x - mx)
    # to each fixed sample. Sum the three coefficients before evaluating.
    wa = window(alpha)

    def gradient(u, v, mu, mv, variance):
        beta = np.divide(-2 * scores, variance, out=np.zeros_like(variance), where=active)
        return wa * v + window(beta) * u - window(alpha * mv + beta * mu)

    gx = gradient(x, y, mx, my, a)
    gy = gradient(y, x, my, mx, b)

    def restore(v):
        if v.shape == shape:
            return v
        out = np.zeros(shape, dtype=v.dtype)
        out[region] = v
        return out

    return LocalCorrelation(restore(scores), restore(gx), restore(gy),
                            restore(active), x.shape, recentered)
