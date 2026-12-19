"""Evaluate real scalar fields from per-axis CSR weights, with bounded storage."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import issparse


class _Axis(ct.Structure):
    _fields_ = [("offset", ct.c_void_p), ("index", ct.c_void_p),
                ("weight", ct.c_void_p), ("rows", ct.c_int64), ("cols", ct.c_int64)]


@lru_cache(maxsize=1)
def _worker():
    try:
        library = ct.CDLL(str(Path(__file__).with_name("_field.so")))
    except OSError as exc:
        raise RuntimeError("Install a wheel built with WARPPREP_FIELD=1") from exc
    add = library.accumulate_field_level
    add.argtypes = [ct.POINTER(_Axis), ct.c_void_p, ct.c_void_p]
    add.restype = None
    return add


def _values(data, rank):
    array = np.asarray(data)
    if (array.dtype != np.float32 or array.ndim != rank
            or not np.isfinite(array).all()):
        raise ValueError("Expected finite float32 values with the requested rank")
    return np.require(array, requirements=["C", "A", "O"])


def _axis(w, columns):
    if (not issparse(w) or w.format != "csr" or w.ndim != 2
            or w.shape[0] < 1 or w.shape[1] != columns):
        raise ValueError("Expected one compatible CSR matrix per axis")
    # Copy and validate both index arrays before releasing the GIL.
    if any(a.dtype.kind != "i" or a.ndim != 1 for a in (w.indptr, w.indices)):
        raise ValueError("Invalid sparse index arrays")
    offsets = np.array(w.indptr, dtype=np.int64, copy=True, order="C")
    indices = np.array(w.indices, dtype=np.int64, copy=True, order="C")
    values = _values(w.data, 1)
    if (offsets.size != w.shape[0] + 1 or offsets[0] != 0
            or offsets[-1] != len(indices) or len(indices) != len(values)
            or np.any(offsets[1:] < offsets[:-1])
            or np.any(indices < 0) or np.any(indices >= columns)):
        raise ValueError("Invalid sparse row or column")
    # Check the actual index order even if the sparse object cached its flags.
    for start, end in zip(offsets[:-1], offsets[1:]):
        if np.any(np.diff(indices[start:end]) <= 0):
            raise ValueError("Column indices must be unique and increasing")
    return offsets, indices, values


def evaluate_field(levels):
    """Sum scalar tensor-product levels, retaining the given level order.

    Each item is (coefficients, weights), with a finite float32 volume and
    three canonical float32 CSR matrices in the same axis order. The matrix
    rows specify output locations and columns index the input coefficients.
    All levels must share an output shape. Callers supply the correct physical
    basis. No pose, boundary condition or world space is inferred.
    """
    result = None
    for coeff, weights in levels:
        data = _values(coeff, 3)
        if min(data.shape) == 0 or len(weights) != 3:
            raise ValueError("Each nonempty volume needs three weight matrices")
        buffers = [_axis(w, n) for w, n in zip(weights, data.shape)]
        shape = tuple(len(a[0]) - 1 for a in buffers)
        if result is None:
            result = np.zeros(shape, dtype=np.float32)
        elif result.shape != shape:
            raise ValueError("Inconsistent field grids")
        axes = (_Axis * 3)(*(
            _Axis(*(a.ctypes.data for a in arrays), dim, nc)
            for arrays, dim, nc in zip(buffers, shape, data.shape)
        ))
        _worker()(axes, data.ctypes.data, result.ctypes.data)
    if result is None:
        raise ValueError("A field requires at least one coefficient level")
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite output from tensor product")
    return result
