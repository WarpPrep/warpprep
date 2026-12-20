"""Explicit, single-level symmetric registration on a physical lattice.

The host owns the pyramid, initialization, stopping rule and final composition.
All coordinates and displacements use RAS millimeters. Spatial arrays use ZYX.
"""
from __future__ import annotations

import ctypes as ct
import math
import operator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np

from warpprep.core.geometry import Grid


@dataclass(frozen=True, eq=False)
class HalfFields:
    """Maps from each image side to the middle, followed by their inverses.

    The moving side is in the linear prealignment frame. Its inverse field is
    applied before the moving linear queue. Arrays have shape (Z, Y, X, 3).
    """

    fixed: np.ndarray
    moving: np.ndarray
    inverse_fixed: np.ndarray
    inverse_moving: np.ndarray

    def arrays(self):
        return self.fixed, self.moving, self.inverse_fixed, self.inverse_moving


@dataclass(frozen=True)
class Iteration:
    """One-based step and the two negative local squared correlation means."""

    number: int
    fixed_score: float
    moving_score: float

    @property
    def score(self) -> float:
        return float(np.float32(self.fixed_score + self.moving_score) * np.float32(0.5))


@dataclass(frozen=True)
class LevelResult:
    fields: HalfFields
    history: tuple[Iteration, ...]
    stopped: bool
    backend: str
    threads: int | None
    device: int | None
    partitions: int
    inverse_iterations: tuple[int, int, int, int]
    workspace_bytes: int


# Discrete Gaussian with variance 3 voxels squared, truncated to 13 taps.
_HALF = (0.0010801475727930665, 0.004543364513665438, 0.01622469536960125,
         0.04780922085046768, 0.11184313893318176, 0.19693340361118317)
_TAPS = np.array((*_HALF, 0.2431320697069168, *reversed(_HALF)), dtype=np.float32)
_TAPS.flags.writeable = False
_P = ct.c_void_p
_VISIT = ct.CFUNCTYPE(ct.c_int, _P, ct.c_float, ct.c_float)


@lru_cache(maxsize=2)
def _link(backend):
    if backend not in ("cpu", "cuda"):
        raise ValueError("Select either cpu or cuda explicitly")
    file = Path(__file__).with_name(f"_symmetric_{backend}.so")
    try:
        library = ct.CDLL(str(file))
        kind = library.warpprep_symmetric_kind_v1
        kind.argtypes = []
        kind.restype = ct.c_int
        run = library.warpprep_symmetric_v1
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"Cannot load the optional {backend} symmetric solver") from exc
    if kind() != (1 if backend == "cpu" else 2):
        raise RuntimeError("Wrong symmetric solver backend")
    run.argtypes = [ct.c_int, _P, _P, _P, _P, ct.c_float, _P, _P, _P,
                    ct.c_int, ct.c_int, _P, _VISIT, _P]
    run.restype = ct.c_int
    return run


def _integer(value, name, lo, hi):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        v = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not lo <= v <= hi:
        raise ValueError(f"{name} must lie in [{lo}, {hi}]")
    return v


def _array(a, shape, name, *, owned=False):
    x = np.asarray(a)
    if x.dtype != np.float32 or x.shape != shape:
        raise ValueError(f"{name} must be float32 with shape {shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} contains nonfinite values")
    if owned:
        return np.array(x, dtype=np.float32, order="C", copy=True)
    return np.require(x, requirements=("C", "A"))


def _geometry(domain, fixed, moving, transforms, world_to_index_bases=None):
    if world_to_index_bases is None:
        bases = (None, None, None)
    else:
        bases = tuple(world_to_index_bases)
        if len(bases) != 3:
            raise ValueError("Expected three inverse bases in domain, fixed, moving order")
    dims, info = [], []
    for g, hint in zip((domain, fixed, moving), bases):
        if not isinstance(g, Grid):
            raise TypeError("All image lattices must be Grid instances")
        if min(g.shape) < 2 or max(g.shape) > 4096 or math.prod(g.shape) > (2**31 - 1) // 8:
            raise ValueError("Unsupported volume shape")
        dims.extend(g.shape)
        info.extend(g.affine[:3, 3])
        # A host may already have this inverse. Inverting twice can change
        # the last bit of an oblique basis and move a sample across a tie.
        basis = g.affine[:3, :3]
        if hint is None:
            inverse = np.linalg.inv(basis)
        else:
            inverse = np.asarray(hint)
            if (inverse.shape != (3, 3) or inverse.dtype != np.float64
                    or not np.isfinite(inverse).all()):
                raise ValueError("Each inverse basis must be a finite float64 3 by 3 matrix")
            with np.errstate(over="ignore", invalid="ignore"):
                residual = max(
                    np.max(np.abs(a @ b - np.eye(3)))
                    for a, b in ((basis, inverse), (inverse, basis))
                )
            if not residual <= 5e-13:
                raise ValueError("Inverse basis disagrees with grid orientation or spacing")
        info.extend(inverse.ravel())
    lattice = domain.affine[:3, :3]
    h = np.diag(lattice)
    if not np.array_equal(lattice, np.diag(h)):
        raise ValueError("The evaluation lattice must be diagonal in RAS")
    info.extend(h)
    if not np.isfinite(info).all() or not np.all(np.isfinite(np.float32(info))):
        raise ValueError("Geometry exceeds the solver precision")
    queue = tuple(transforms)
    if not queue:
        queue = (np.eye(4),)
    if len(queue) > 4:
        raise ValueError("At most four affine components are supported")
    pose = []
    for v in queue:
        a = np.asarray(v)
        if a.shape != (4, 4) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
            raise ValueError("Invalid linear transform")
        a = a.astype(np.float32)
        if (not np.isfinite(a).all() or not np.array_equal(a[3], [0, 0, 0, 1])
                or not np.linalg.det(a[:3, :3].astype(np.float64)) > 0):
            raise ValueError("Expected an orientation-preserving affine matrix")
        pose.extend(a[:3, :3].ravel())
        pose.extend(a[:3, 3])
    dims.append(len(queue))
    return np.array(dims, np.int32), np.array(info, np.float64), np.array(pose, np.float32)


def solve_level(
    fixed: np.ndarray,
    moving: np.ndarray,
    *,
    fixed_grid: Grid,
    moving_grid: Grid,
    domain: Grid,
    backend: Literal["cpu", "cuda"],
    iterations: int,
    work_units: int,
    initial: HalfFields | None = None,
    linear_queue: Sequence[np.ndarray] = (),
    world_to_index_bases: Sequence[np.ndarray | None] | None = None,
    learning_rate: float = 0.1,
    threads: int | None = None,
    device: int | None = None,
    stop: Callable[[Iteration], bool] | None = None,
) -> LevelResult:
    """Run one dense 3D scale, with no intensity preprocessing or metric mask.

    Inputs are smoothed float32 scalar volumes. The moving linear queue
    (A, B, C) acts on a point as A(B(C(p))). Its members are evaluated
    individually in float32. The domain has signed diagonal spacing. Image
    grids may be oblique. work_units controls z partitioning of the score
    and is independent of worker count. Increasing it can change rounding.

    Optional world_to_index_bases preserve the host's inverse bases for
    the domain, fixed and moving grids, in that order. Each entry is a
    float64 3 by 3 matrix or None to derive it from the grid. Origins
    always come from the grids.

    A callback returns True after the last desired update. Exceptions abort
    the solve. Inputs are borrowed read-only during the call. Field outputs
    are independent copies. No fallback, file I/O or global thread changes.
    """
    cap = _integer(iterations, "iterations", 1, 200)
    units = _integer(work_units, "work_units", 1, 4096)
    if backend == "cpu" and device is None:
        target = _integer(1 if threads is None else threads, "threads", 1, 256)
    elif backend == "cuda" and threads is None:
        target = _integer(0 if device is None else device, "device", 0, 2**31 - 1)
    else:
        raise ValueError("Use threads with cpu or device with cuda")
    if stop is not None and not callable(stop):
        raise TypeError("stop must be callable")
    if isinstance(learning_rate, (bool, np.bool_)) or not 0 < learning_rate <= 1:
        raise ValueError("Expected a positive learning rate of at most one")
    lr = np.float32(learning_rate)
    if not lr > 0:
        raise ValueError("Learning rate underflows float32")
    dims, info, pose = _geometry(
        domain, fixed_grid, moving_grid, linear_queue, world_to_index_bases
    )
    f = _array(fixed, fixed_grid.shape[::-1], "fixed")
    m = _array(moving, moving_grid.shape[::-1], "moving")
    run = _link(backend)
    field_shape = (*domain.shape[::-1], 3)
    if initial is None:
        state = HalfFields(*(np.zeros(field_shape, np.float32) for _ in range(4)))
    else:
        if not isinstance(initial, HalfFields):
            raise TypeError("Expected four initial HalfFields")
        state = HalfFields(*(_array(a, field_shape, "field", owned=True) for a in initial.arrays()))
    buffers = (_P * 4)(*(a.ctypes.data for a in state.arrays()))
    diag = np.zeros(16, dtype=np.float64)
    history, errors = [], []
    stopped = False

    @_VISIT
    def receive(_, left, right):
        nonlocal stopped
        try:
            if not (math.isfinite(left) and math.isfinite(right)):
                raise FloatingPointError("Nonfinite local correlation")
            item = Iteration(len(history) + 1, left, right)
            history.append(item)
            if stop is not None:
                value = stop(item)
                if not isinstance(value, (bool, np.bool_)):
                    raise TypeError("The stop callback must return a boolean")
                stopped = bool(value)
            return int(stopped)
        except BaseException as exc:
            errors.append(exc)
            return -1

    status = run(
        target, dims.ctypes.data, info.ctypes.data, pose.ctypes.data, _TAPS.ctypes.data,
        float(lr), f.ctypes.data, m.ctypes.data, buffers, cap, units, _P(1),
        receive, diag.ctypes.data,
    )
    if errors:
        raise errors[0]
    if status:
        raise RuntimeError(f"Symmetric {backend} solver exited with status {status}")
    if (diag[13] != (1 if backend == "cpu" else 2) or diag[10] != len(history)
            or not 1 <= len(history) <= cap or (not stopped and len(history) != cap)
            or (backend == "cuda" and diag[12] != target)):
        raise RuntimeError("Invalid backend diagnostics")
    if not all(np.isfinite(a).all() for a in state.arrays()):
        raise FloatingPointError("Nonfinite registration field")
    return LevelResult(
        state, tuple(history), stopped, backend,
        int(diag[12]) if backend == "cpu" else None,
        int(diag[12]) if backend == "cuda" else None,
        int(diag[11]), tuple(map(int, diag[6:10])), int(diag[1]),
    )
