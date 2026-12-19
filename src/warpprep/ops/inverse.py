"""Internal routines for the trilinear verification and point inverse API."""
import ctypes as ct
import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np


_CORNERS = tuple(itertools.product((0, 1), repeat=3))
_CAPACITY = 512


@lru_cache(maxsize=1)
def _library():
    path = Path(__file__).with_name("_inverse.so")
    if not path.is_file():
        return None
    lib = ct.CDLL(str(path))
    f = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    i = np.ctypeslib.ndpointer(np.int64, flags=("C_CONTIGUOUS", "ALIGNED"))
    j = np.ctypeslib.ndpointer(np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.wp_scan.argtypes = [ct.c_int64]*3 + [f]*4 + [ct.c_double]*2 + [f, i, ct.c_int64, i]
    lib.wp_scan.restype = None
    lib.wp_solve.argtypes = [ct.c_int64]*4 + [f]*3 + [ct.c_double]*2 + [ct.c_int, f, j, j, f]
    lib.wp_solve.restype = None
    return lib


def _backend(name):
    if name not in ("auto", "native", "numpy"):
        raise ValueError("Select auto, native or numpy")
    if name == "numpy":
        return name
    if _library() is not None:
        return "native"
    if name == "native":
        raise RuntimeError("This build lacks the native inverse backend")
    return "numpy"


def _corner_columns(values, basis, indices, corner):
    """Columns of dF/dijk at one incident corner of each indexed cell."""
    k = np.empty((len(indices), 3, 3))
    vertex = indices + corner
    for col in range(3):
        edge = vertex.copy()
        edge[:, col] = indices[:, col]
        first = values[tuple(edge.T)]
        edge[:, col] += 1
        k[:, :, col] = basis[:, col] + (values[tuple(edge.T)] - first)
    return k


def _det(k):
    a, b, c = k[..., 0, :].T
    d, e, f = k[..., 1, :].T
    g, h, i = k[..., 2, :].T
    return a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)


def _scan(values, basis, p, mu, backend, block_size, magnitude):
    left = np.ascontiguousarray(basis.T @ p)
    metric = np.ascontiguousarray(mu * (basis.T @ basis))
    size = np.array(values.shape[:3]) - 1
    minima = np.full(4, np.inf)
    failed = np.empty(_CAPACITY, np.int64)
    counts = np.zeros(2, np.int64)

    # Floating-point guard bands. Very poorly scaled cases can be inconclusive.
    eps = np.finfo(np.float64).eps
    scale = np.abs(basis).max()
    deriv = scale + 2.*magnitude
    margin = 256.*eps*max(1., 9.*scale*np.abs(p).max()*deriv + 3.*mu*scale**2)
    volume = _det(basis)
    det_scale = 128.*eps*deriv / abs(volume)
    if backend == "native":
        _library().wp_scan(*values.shape[:3], values, basis, left, metric, margin,
                           det_scale, minima, counts, _CAPACITY, failed)
        return minima, counts, failed[:counts[0]]

    for start in range(0, int(size.prod()), block_size):
        offsets = np.arange(start, min(start + block_size, int(size.prod())))
        indices = np.column_stack(np.unravel_index(offsets, size))
        invalid = np.zeros(len(offsets), bool)
        reversed_at_corner = np.zeros(len(offsets), bool)
        for corner in _CORNERS:
            k = _corner_columns(values, basis, indices, corner)
            h = left @ k
            s = .5*(h+h.swapaxes(1, 2)) - metric
            xx, xy, xz = s[:, 0, :].T
            yy, yz = s[:, 1, 1:].T
            zz = s[:, 2, 2]
            m2 = xx*yy-xy*xy
            m3 = m2*zz-xx*yz*yz-yy*xz*xz+2.*xy*xz*yz
            det = _det(k)/volume
            det_floor = det_scale*np.abs(k).max(axis=(1, 2))**2
            minima = np.minimum(minima, [xx.min(), m2.min(), m3.min(), det.min()])
            peak = np.maximum(1., np.abs(s).max(axis=(1, 2))) + margin
            invalid |= ~((xx > margin) & (m2 > 4.*margin*peak)
                         & (m3 > 18.*margin*peak*peak) & (det > det_floor))
            reversed_at_corner |= det < -det_floor
        bad = offsets[invalid]
        head = counts[0]
        if head < _CAPACITY:
            failed[head:head+len(bad)] = bad[:_CAPACITY-head]
        counts += (len(bad), int(reversed_at_corner.sum()))
    return minima, counts, failed[:counts[0]]


def _evaluate(values, basis, pos, target, *, jacobian=False):
    cell = np.minimum(pos.astype(np.int64), np.array(values.shape[:3])-2)
    f = pos-cell
    r = pos @ basis.T - target
    jac = np.broadcast_to(basis, (len(pos), 3, 3)).copy() if jacobian else None
    for i, j, k in _CORNERS:
        a = f[:, 0] if i else 1.-f[:, 0]
        b = f[:, 1] if j else 1.-f[:, 1]
        c = f[:, 2] if k else 1.-f[:, 2]
        v = values[tuple((cell + (i, j, k)).T)]
        r += (a*b*c)[:, None]*v
        if jacobian:
            jac[:, :, 0] += ((1. if i else -1.)*b*c)[:, None]*v
            jac[:, :, 1] += ((1. if j else -1.)*a*c)[:, None]*v
            jac[:, :, 2] += ((1. if k else -1.)*a*b)[:, None]*v
    return r, jac


def _solve(values, basis, pos, target, tol, edge_tol, limit, backend):
    """Update a private chunk of positions and return status, iterations and error."""
    n = len(pos)
    status = np.full(n, 2, np.int32)
    steps = np.zeros(n, np.int32)
    errors = np.full(n, np.inf)
    if backend == "native":
        _library().wp_solve(n, *values.shape[:3], values, basis, target, tol, edge_tol,
                             limit, pos, status, steps, errors)
        return status, steps, errors

    upper = np.array(values.shape[:3])-1
    np.clip(pos, 0, upper, out=pos)
    active = np.arange(n)
    for count in range(limit+1):
        if not len(active):
            break
        x = pos[active]
        r, jac = _evaluate(values, basis, x, target[active], jacobian=True)
        errors[active] = np.linalg.norm(r, axis=1)
        steps[active] = count
        edge = np.any((x == 0.) | (x == upper), axis=1)
        done = errors[active] <= np.where(edge, edge_tol, tol)
        status[active[done]] = 0
        active = active[~done]
        if not len(active):
            break
        if count == limit:
            status[active] = 3
            break
        # A singleton last dimension works with NumPy 1.x and 2.x alike.
        try:
            d = np.linalg.solve(jac[~done], r[~done, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            d = np.full((len(active), 3), np.nan)
            for row, (k, rhs) in enumerate(zip(jac[~done], r[~done])):
                try:
                    d[row] = np.linalg.solve(k, rhs)
                except np.linalg.LinAlgError:
                    continue
        pending = np.flatnonzero(np.isfinite(d).all(axis=1))
        accepted = np.zeros(len(active), bool)
        w = 1.
        while len(pending) and w > 1.e-8:
            sel = active[pending]
            trial = np.clip(pos[sel]-w*d[pending], 0., upper)
            err = _evaluate(values, basis, trial, target[sel])[0]
            keep = np.linalg.norm(err, axis=1) < errors[sel]
            pos[sel[keep]] = trial[keep]
            accepted[pending[keep]] = True
            pending = pending[~keep]
            w *= .5
        active = active[accepted]
    return status, steps, errors
