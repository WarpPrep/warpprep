"""Internal integer comparison for a single trilinear absolute-index grid."""
import ctypes as ct
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

PARTS = 4096
UNIT = 1 << 30
_SCALE = 1 << 20
_CAPACITY = 1024
_BITS = tuple(product((0, 1), repeat=3))


@lru_cache(maxsize=1)
def _library():
    file = Path(__file__).with_name("_orientation.so")
    if not file.is_file():
        return None
    lib = ct.CDLL(str(file))
    lib.wp_orientation_supported.argtypes = []
    lib.wp_orientation_supported.restype = ct.c_int
    if not lib.wp_orientation_supported():
        return None
    integer = np.ctypeslib.ndpointer(dtype=np.int64, flags=("C_CONTIGUOUS", "ALIGNED"))
    real = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.wp_orientation.argtypes = [real, integer, ct.c_int64, ct.c_int64, ct.c_int64,
                                   integer, integer, ct.c_int64]
    lib.wp_orientation.restype = ct.c_int
    return lib


def backend(name):
    if name not in ("auto", "python", "native"):
        raise ValueError("Choose auto, python or native")
    if name == "python":
        return name
    if _library() is not None:
        return "native"
    if name == "native":
        raise RuntimeError("The native orientation backend is unavailable")
    return "python"


def _rounded(a, b):
    return (1 if a >= 0 else -1) * ((2*abs(a)+b)//(2*b))


def _quantized(v, c):
    raw = [_rounded(*float(a*UNIT).as_integer_ratio()) for a in map(float, v)]
    return tuple(_rounded(sum(u*w for u, w in zip(row, raw)), 1 << 40) for row in c)


def _positive(edges, p):
    shift = 2*(_SCALE*(PARTS-p)-22*PARTS)
    m = [[p*(edges[i][j]+edges[j][i]) + (shift if i == j else 0)
          for j in range(3)] for i in range(3)]
    a, b, c = m[0]
    d, e = m[1][1:]
    f = m[2][2]
    return (a > 0 and a*d > b*b and
            a*d*f+2*b*c*e-a*e*e-b*b*f-c*c*d > 0)


def _python(indices, coefficient):
    # Deliberately use unbounded integers and a small cache. This is a reference
    # path for checking a kernel, including on hosts without a wide integer type.
    basis = coefficient.tolist()

    @lru_cache(maxsize=16384)
    def fetch(i, j, k):
        return _quantized(indices[i, j, k], basis)

    p, count, last = PARTS, 0, -1
    sites = []
    cells = product(*(range(n-1) for n in indices.shape[:3]))
    for cell_id, cell in enumerate(cells):
        v = [fetch(*(a+b for a, b in zip(cell, delta))) for delta in _BITS]
        for corner in range(8):
            edges = [tuple(b-a for a, b in zip(v[corner & ~bit], v[corner | bit]))
                     for bit in (4, 2, 1)]
            if any(abs(x) > 1 << 25 for row in edges for x in row):
                raise ValueError("Quantized edge exceeds the supported range")
            if _positive(edges, PARTS):
                continue
            count += 1
            if len(sites) < _CAPACITY:
                sites.append(8*cell_id+corner)
            lo, hi = 0, PARTS+1
            while hi-lo > 1:
                mid = (lo+hi)//2
                if _positive(edges, mid):
                    lo = mid
                else:
                    hi = mid
            if lo < p:
                p, last = lo, 8*cell_id+corner
    return p, count, last, tuple(sites)


def check(indices, coefficient, mode):
    mode = backend(mode)
    a = np.asarray(indices)
    c = np.asarray(coefficient)
    if (a.dtype != np.float32 or a.ndim != 4 or a.shape[3] != 3 or
            min(a.shape[:3]) < 2 or max(a.shape[:3]) > 1024 or a.size > 90000000 or
            not (-2048 <= a.min() and a.max() <= 2048)):
        raise ValueError("Invalid absolute-index field, grid size or value range")
    if (c.dtype != np.int64 or c.shape != (3, 3) or
            not (-16*UNIT <= c.min() and c.max() <= 16*UNIT)):
        raise ValueError("Invalid integer coordinate basis")
    if mode == "python":
        return _python(a, c)
    report = np.zeros(3, np.int64)
    sites = np.empty(_CAPACITY, np.int64)
    code = _library().wp_orientation(
        np.require(a, requirements=["C", "A"]), np.require(c, requirements=["C", "A"]),
        *a.shape[:3], report, sites, _CAPACITY,
    )
    if code == 4:
        raise ValueError("Quantized edge exceeds the supported range")
    if code == 6:
        raise MemoryError("Insufficient memory for the orientation check")
    if code:
        raise RuntimeError(f"Orientation check failed ({code})")
    p, count, last = map(int, report)
    return p, count, last, tuple(map(int, sites[:min(_CAPACITY, count)]))
