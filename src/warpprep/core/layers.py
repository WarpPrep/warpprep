"""Globally invertible compositions of small, trilinear RAS-mm displacements."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import inf, nextafter, sqrt
from numbers import Real

import numpy as np

from .displacement import Displacement
from .geometry import Grid
from .trilinear import InverseStatus, _affine, _freeze, _points, _positive_int, _real
from ..ops import layers as _ops


@dataclass(frozen=True, slots=True, eq=False)
class LayerSamples:
    """A row is extrapolated if any forward sample left its closed grid."""

    points: np.ndarray
    extrapolated: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class LayerInverse:
    """Only converged rows carry points and usable extrapolation flags."""

    points: np.ndarray
    extrapolated: np.ndarray
    status: np.ndarray
    iterations: np.ndarray
    residual_mm: np.ndarray

    @property
    def converged(self):
        return self.status == InverseStatus.CONVERGED


def _edge_lengths(values):
    """Upper bounds on parallel edge lengths, computed in bounded slabs."""
    maxima = np.zeros(3)
    rows = max(1, 262144 // (values.shape[1] * values.shape[2]))
    for axis in range(3):
        for i in range(0, values.shape[0] - (axis == 0), rows):
            d = np.diff(values[i:i + rows + (axis == 0)], axis=axis)
            # One subtraction and at most five operations per squared norm.
            # Pad normal arithmetic and cover loss of tiny squared terms.
            sq = d[..., 0]**2 + d[..., 1]**2 + d[..., 2]**2
            maxima[axis] = max(maxima[axis], float(sq.max()))
    return np.sqrt(maxima) * (1 + 64 * np.finfo(float).eps) + 1.e-145


def _det(a):
    x, y, z = a
    return sum(x[i] * (y[(i+1) % 3] * z[(i+2) % 3]
                       - y[(i+2) % 3] * z[(i+1) % 3]) for i in range(3))


def _bound(basis, inverse, edges):
    """Maximize the directional bound over eight sign choices.

    Compute the small systems as fractions for both the mathematical
    basis inverse and its stored floating-point approximation.
    """
    m = [[Fraction(float(x)) for x in row] for row in basis.T]
    r = [[Fraction(float(x)) for x in row] for row in inverse.T]
    det = _det(m)
    if not det:
        raise ValueError("Degenerate grid basis")
    b = [Fraction(float(x)) for x in edges]
    maximum = Fraction()
    for signs in product((-1, 1), repeat=3):
        g = [s * e for s, e in zip(signs, b)]
        exact = [_det([[g[i] if j == k else m[i][j] for j in range(3)]
                       for i in range(3)]) / det for k in range(3)]
        stored = [sum(x * y for x, y in zip(row, g)) for row in r]
        maximum = max(maximum, sum(x*x for x in exact), sum(x*x for x in stored))
    result = sqrt(float(maximum))
    while Fraction(result)**2 < maximum:
        result = nextafter(result, inf)
    return result


@dataclass(frozen=True, init=False, slots=True, eq=False, repr=False)
class ContractiveStep:
    """Snapshot of x -> x + u(x) with a strict contraction bound on u.

    Components are physical RAS displacements in millimetres. Extend the
    displacement by clamping the grid indices outside the closed grid.
    This does not extend the support of any image.
    """

    source_space: str
    target_space: str
    repetitions: int
    lipschitz: float
    _values: np.ndarray
    _world_to_grid: np.ndarray
    _origin: np.ndarray

    def __init__(self, field: Displacement, *, repetitions=1):
        repetitions = _positive_int(repetitions, "repetitions")
        if not isinstance(field, Displacement) or not isinstance(field.domain, Grid):
            raise TypeError("Expected a Displacement on a Grid")
        for name in (field.source_space, field.target_space):
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Both spaces must be named")
        if repetitions != 1 and field.source_space != field.target_space:
            raise ValueError("A repeated step must map a space into itself")
        shape = field.domain.shape
        a = _affine(field.domain.affine, grid=True)
        data = _real(field.values, "displacements", 1.e6)
        if min(shape) < 2 or data.shape != (*shape, 3):
            raise ValueError("Expected three components and at least two points per axis")
        values = _freeze(data)
        basis = a[:3, :3]
        inverse = _freeze(np.linalg.inv(basis))
        bound = _bound(basis, inverse, _edge_lengths(values))
        if not bound < 1. - 1.e-12:
            raise ValueError("Step lacks a strict displacement contraction bound")
        object.__setattr__(self, "source_space", field.source_space)
        object.__setattr__(self, "target_space", field.target_space)
        object.__setattr__(self, "repetitions", repetitions)
        object.__setattr__(self, "lipschitz", bound)
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_origin", _freeze(a[:3, 3]))
        object.__setattr__(self, "_world_to_grid", inverse)


@dataclass(frozen=True, init=False, slots=True, eq=False, repr=False)
class ContractiveChain:
    """Evaluate each step in the given order, without rasterizing the composition."""

    steps: tuple[ContractiveStep, ...]
    backend: str
    source_space: str
    target_space: str
    total_steps: int

    def __init__(self, steps, *, backend="auto"):
        items = tuple(steps)
        if not items or not all(isinstance(x, ContractiveStep) for x in items):
            raise ValueError("Expected a nonempty sequence of contractive steps")
        if any(a.target_space != b.source_space for a, b in zip(items, items[1:])):
            raise ValueError("Consecutive spaces must match in evaluation order")
        total = _positive_int(sum(x.repetitions for x in items), "total steps")
        object.__setattr__(self, "steps", items)
        object.__setattr__(self, "backend", _ops.backend(backend))
        object.__setattr__(self, "source_space", items[0].source_space)
        object.__setattr__(self, "target_space", items[-1].target_space)
        object.__setattr__(self, "total_steps", total)

    def apply(self, points, *, chunk_size=32768):
        """Return physical target coordinates and per-point extrapolation flags."""
        n = _positive_int(chunk_size, "chunk_size")
        x = _points(points)
        return LayerSamples(*_ops.forward(self.steps, self.backend, x, n))

    def inverse(self, points, *, tolerance_mm=1.e-6, max_iterations=128, chunk_size=32768):
        """Invert each step and check the complete forward residual in mm.

        max_iterations limits each step separately. A small residual is
        not an upper bound on source error. Failed rows have NaN points.
        """
        n = _positive_int(chunk_size, "chunk_size")
        limit = _positive_int(max_iterations, "max_iterations")
        y = _points(points)
        if (isinstance(tolerance_mm, bool) or not isinstance(tolerance_mm, Real)
                or not 0 < tolerance_mm < inf):
            raise ValueError("Expected a finite positive tolerance in mm")
        tol = float(tolerance_mm)
        local = min(1.e-9, tol / self.total_steps)
        x, iterations, reached = _ops.reverse(self.steps, self.backend, y, n, local, limit)
        residual = np.full(len(x), np.nan)
        outside = np.zeros(len(x), dtype=bool)
        status = np.full(len(x), InverseStatus.ITERATION_LIMIT, np.int32)
        for start in range(0, len(x), n):
            rows = np.flatnonzero(reached[start:start+n]) + start
            if not len(rows):
                continue
            check, flags = _ops.forward(self.steps, self.backend, x[rows], n)
            outside[rows] = flags
            residual[rows] = np.linalg.norm(check - y[rows], axis=1)
            status[rows] = np.where(residual[rows] <= tol, InverseStatus.CONVERGED,
                                    InverseStatus.STALLED)
        failed = status != InverseStatus.CONVERGED
        outside[failed] = False
        x[failed] = np.nan
        return LayerInverse(x, outside, status, iterations, residual)
