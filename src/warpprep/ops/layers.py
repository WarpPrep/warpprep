"""Internal NumPy evaluator and optional C ABI for ordered displacement steps."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _library():
    file = Path(__file__).with_name("_layers.so")
    if not file.is_file():
        return None
    lib = ct.CDLL(str(file))
    def array(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))
    real, integer, byte = map(array, (np.float64, np.int64, np.uint8))
    lib.wp_layers.argtypes = [
        ct.c_int64, ct.POINTER(ct.c_void_p), integer, real,
        ct.c_int64, real, ct.c_int, ct.c_double, real, byte, integer,
    ]
    lib.wp_layers.restype = ct.c_int
    return lib


def backend(name):
    if name not in ("auto", "numpy", "native"):
        raise ValueError("Choose auto, numpy or native")
    if name == "numpy":
        return name
    if _library() is not None:
        return "native"
    if name == "native":
        raise RuntimeError("The native layers backend is unavailable")
    return "numpy"


def _sample(step, p):
    u = step._values
    q = p - step._origin
    h = step._world_to_grid
    index = q[:, :1] * h[:, 0] + q[:, 1:2] * h[:, 1] + q[:, 2:] * h[:, 2]
    upper = np.asarray(u.shape[:3]) - 1
    outside = ((index < 0.) | (index > upper)).any(axis=1)
    index = np.clip(index, 0., upper)
    first = np.minimum(index.astype(np.int64), upper-1)
    x, y, z = first.T
    dx, dy, dz = (t[:, None] for t in (index-first).T)

    def slab(a):
        low = (1-dz) * u[a, y, z] + dz * u[a, y, z+1]
        high = (1-dz) * u[a, y+1, z] + dz * u[a, y+1, z+1]
        return (1-dy) * low + dy * high

    return (1-dx) * slab(x) + dx * slab(x+1), outside


def _reverse(steps, target, tol, limit):
    x = target.copy()
    active = np.ones(len(x), dtype=bool)
    count = np.zeros(len(x), np.int64)
    for step in reversed(steps):
        k = step.lipschitz
        for _ in range(step.repetitions):
            ids = np.flatnonzero(active)
            if not len(ids):
                return x, active, count
            q = x.copy()
            for _ in range(limit):
                prev = x[ids]
                x[ids] = q[ids] - _sample(step, prev)[0]
                count[ids] += 1
                gap = x[ids] - prev
                size = np.sqrt(gap[:, 0]**2 + gap[:, 1]**2 + gap[:, 2]**2)
                ids = ids[size * k > tol * (1-k)]
                if not len(ids):
                    break
            active[ids] = False
    return x, active, count


def _native(steps, p, tol=0., limit=0):
    grids = []
    meta = []
    for step in steps:
        v = step._values
        if (v.ndim != 4 or v.shape[-1] != 3 or min(v.shape[:3]) < 2
                or v.dtype != np.float64 or not v.flags.c_contiguous or not v.flags.aligned):
            raise ValueError("Invalid field storage")
        grids.append([*v.shape[:3], step.repetitions])
        meta.append([*step._world_to_grid.ravel(), *step._origin, step.lipschitz])
    params = np.require(meta, dtype='f8', requirements=['C', 'A'])
    if params.shape != (len(steps), 13):
        raise ValueError("Invalid field geometry")
    fields = (ct.c_void_p * len(steps))(*(s._values.ctypes.data for s in steps))
    data = np.require(p, dtype='f8', requirements=['C', 'A'])
    if data.shape != (len(p), 3):
        raise ValueError("Invalid point block")
    out = np.empty_like(data)
    flags = np.empty(len(p), dtype=np.uint8)
    iters = np.empty(len(p), dtype=np.int64)
    code = _library().wp_layers(len(steps), fields, np.asarray(grids, dtype=np.int64), params,
                                len(p), data, limit, tol, out, flags, iters)
    if code:
        raise RuntimeError("Invalid arguments to the layer evaluator")
    return out, flags.view(np.bool_), iters


def forward(steps, engine, points, n):
    output = np.empty(points.shape, np.float64)
    outside = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), n):
        rows = slice(start, start+n)
        if engine == "native":
            output[rows], outside[rows], _ = _native(steps, points[rows])
        else:
            p = points[rows].copy()
            for step in steps:
                for _ in range(step.repetitions):
                    u, flag = _sample(step, p)
                    p += u
                    outside[rows] |= flag
            output[rows] = p
    return output, outside


def reverse(steps, engine, points, n, tol, limit):
    output = np.empty(points.shape, np.float64)
    iterations = np.empty(len(points), np.int64)
    reached = np.zeros(len(points), dtype=bool)
    evaluate = _native if engine == "native" else _reverse
    for start in range(0, len(points), n):
        rows = slice(start, start+n)
        output[rows], reached[rows], iterations[rows] = evaluate(steps, points[rows], tol, limit)
    return output, iterations, reached
