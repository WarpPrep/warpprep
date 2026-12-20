"""Orientation-preserving trilinear maps represented by absolute target indices."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

import numpy as np

from .geometry import Grid
from .trilinear import (_adjusted_coordinates, _affine, _freeze, _points,
                        _positive_int, _real)
from ..ops import orientation as _ops


@dataclass(frozen=True, slots=True)
class OrientationAttempt:
    """A matrix is used only as an orientation witness unless scaling is requested."""
    coefficients: tuple
    numerator: int
    failed_corners: int
    limiting_site: int | None


@dataclass(frozen=True, slots=True)
class OrientationReport:
    backend: str
    attempts: tuple[OrientationAttempt, ...]
    selected: int
    cells: int
    max_node_change_mm: float
    denominator: int = _ops.PARTS
    matrix_denominator: int = _ops.UNIT

    @property
    def preserved(self):
        return self.attempts[self.selected].numerator == self.denominator

    @property
    def fraction(self):
        return self.attempts[self.selected].numerator / self.denominator


class AdjustmentRequired(ValueError):
    """No certificate was found without changing the supplied map."""

    def __init__(self, report):
        super().__init__("The original map was not certified. No adjustment was applied.")
        self.report = report


@dataclass(frozen=True, slots=True, eq=False)
class PullSamples:
    points: np.ndarray
    target_indices: np.ndarray
    supported: np.ndarray


def _sign(matrix):
    a, b, c = [[Fraction(float(x)) for x in r] for r in matrix]
    d = (a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2])
         + a[2]*(b[0]*c[1]-b[1]*c[0]))
    if not d:
        raise ValueError("Singular coordinate basis")
    return 1 if d > 0 else -1


def _coefficient(basis, sign):
    b = _real(basis, "coordinate basis", 16.)
    if b.shape != (3, 3):
        raise ValueError("Expected a 3 by 3 coordinate basis")
    c = np.ascontiguousarray(np.rint(b.astype(np.float64)*_ops.UNIT), dtype=np.int64)
    if _sign(c) != sign or np.linalg.cond(c) > 1.e6:
        raise ValueError("Coordinate basis has invalid handedness or conditioning")
    return c


def _initial(values):
    axes = [sorted(set(range(0, n, 16)) | {n-1}) for n in values.shape[:3]]
    i = np.array(list(product(*axes)), dtype=np.int64)
    j = values[tuple(i.T)].astype(np.float64)
    a, _, rank, _ = np.linalg.lstsq(j-j.mean(0), i-i.mean(0), rcond=None)
    if rank != 3:
        raise ValueError("Degenerate starting coordinates. Supply a valid explicit basis.")
    return a.T


def _jacobians(values, sites):
    site = np.asarray(sorted(sites), dtype=np.int64)
    corner = site % 8
    cells = np.unravel_index(site//8, np.array(values.shape[:3])-1)
    v = np.column_stack(cells) + ((corner[:, None] >> np.array([2, 1, 0])) & 1)
    columns = []
    for axis in range(3):
        lo = v.copy()
        lo[:, axis] = cells[axis]
        hi = lo.copy()
        hi[:, axis] += 1
        columns.append(values[tuple(hi.T)].astype(np.float64) - values[tuple(lo.T)])
    return np.stack(columns, axis=2)


def _search(values, initial, sign, mode, refine):
    c = _coefficient(initial, sign)
    seen = set()
    trials = []
    best = -1
    for step in range(5):
        p, count, last, samples = _ops.check(values, c, mode)
        trial = OrientationAttempt(tuple(tuple(map(int, v)) for v in c),
                                   p, count, last if last >= 0 else None)
        trials.append(trial)
        if best < 0 or trials[best].numerator < p:
            best = step
        if p == _ops.PARTS or not refine or step == 4 or len(samples) < count:
            break
        seen.update(samples)
        current = c / _ops.UNIT
        proposal = _adjusted_coordinates(current @ _jacobians(values, seen), current)
        if proposal is None:
            break
        try:
            next_c = _coefficient(proposal, sign)
        except ValueError:
            break
        if any(t.coefficients == tuple(map(tuple, next_c)) for t in trials):
            break
        c = next_c
    return tuple(trials), best


def _interpolate(values, ijk):
    lower = np.minimum(ijk.astype(np.int64), np.array(values.shape[:3])-2)
    f = ijk - lower
    found = np.zeros_like(ijk)
    for bit in product((0, 1), repeat=3):
        weights = np.prod(np.where(bit, f, 1.-f), axis=1)
        found += weights[:, None] * values[tuple((lower+bit).T)]
    return found


def _max_change(values, mid, reference, inverse, linear, blend):
    if blend == 0.:
        return 0.
    # In real arithmetic the node maximum bounds each cell by convexity.
    flat = values.reshape(-1, 3)
    worst = 0.
    for start in range(0, len(flat), 32768):
        v = flat[start:start+32768]
        ids = np.arange(start, start+len(v))
        coords = np.column_stack(np.unravel_index(ids, values.shape[:3]))
        base = (coords-mid) @ inverse.T + reference
        error = (base-v) @ linear.T
        worst = max(worst, float(np.max(np.linalg.norm(error, axis=1))))
    return blend*worst


@dataclass(frozen=True, init=False, slots=True, eq=False, repr=False)
class MonotonePull:
    """Map domain positions to target RAS using a fixed absolute-index grid.

    The original single-precision index array has shape (X,Y,Z,3). Each
    component is measured in target voxels. Only an explicitly requested
    adjustment can change its continuous piecewise trilinear interpolation.
    An inconclusive certificate does not demonstrate a fold.
    """
    domain_space: str
    target_space: str
    report: OrientationReport
    _indices: np.ndarray
    _inverse_domain: np.ndarray
    _target: np.ndarray
    _upper: np.ndarray
    _inverse_basis: np.ndarray
    _mid: np.ndarray
    _reference: np.ndarray
    _guard: float

    def __init__(self, domain, target, indices, *, domain_space, target_space,
                 coordinate_basis=None, refine=True, allow_adjustment=False,
                 backend="auto"):
        mode = _ops.backend(backend)
        if not isinstance(domain, Grid) or not isinstance(target, Grid):
            raise TypeError("Supply domain and target Grid objects")
        if not all(isinstance(s, str) and s.strip() for s in (domain_space, target_space)):
            raise ValueError("Both coordinate space names are required")
        if not all(isinstance(v, bool) for v in (refine, allow_adjustment)):
            raise TypeError("refine and allow_adjustment must be booleans")
        a = _affine(domain.affine, grid=True)
        b = _affine(target.affine, grid=True)
        raw = np.asarray(indices)
        if (raw.dtype != np.float32 or raw.shape != (*domain.shape, 3) or
                min(domain.shape) < 2 or max(domain.shape) > 1024 or raw.size > 90000000):
            raise ValueError("Supply a supported float32 XYZ grid of absolute indices")
        v = np.frombuffer(raw.tobytes(order="C"), dtype=np.float32).reshape(raw.shape)
        if not (-2048 <= v.min() and v.max() <= 2048):
            raise ValueError("Nonfinite or out-of-range index")
        initial = _initial(v) if coordinate_basis is None else coordinate_basis
        sign = _sign(a[:3, :3])*_sign(b[:3, :3])
        trials, chosen = _search(v, initial, sign, mode, refine)
        info = trials[chosen]
        basis = np.array(info.coefficients)/_ops.UNIT
        inverse = np.linalg.inv(basis)
        mid = (np.array(domain.shape)-1.)/2
        origin = _interpolate(v, mid[None, :])[0]
        change = _max_change(v, mid, origin, inverse, b[:3, :3],
                             1.-info.numerator/_ops.PARTS)
        report = OrientationReport(mode, trials, chosen, int(np.prod(np.array(domain.shape)-1)), change)
        if not report.preserved and not allow_adjustment:
            raise AdjustmentRequired(report)
        world = np.linalg.inv(a)
        # Index tolerance for a round trip through domain RAS at a box face.
        magnitude = np.abs(a[:3, :3]) @ np.array(domain.shape) + np.abs(a[:3, 3])
        guard = 128*np.finfo(float).eps * (
            1. + np.max(np.abs(world[:3, :3]) @ magnitude + np.abs(world[:3, 3])))
        object.__setattr__(self, "domain_space", domain_space)
        object.__setattr__(self, "target_space", target_space)
        object.__setattr__(self, "report", report)
        object.__setattr__(self, "_indices", v)
        object.__setattr__(self, "_inverse_domain", _freeze(world))
        object.__setattr__(self, "_target", _freeze(b))
        object.__setattr__(self, "_upper", _freeze(np.array(target.shape)-1))
        object.__setattr__(self, "_inverse_basis", _freeze(inverse))
        object.__setattr__(self, "_mid", _freeze(mid))
        object.__setattr__(self, "_reference", _freeze(origin))
        object.__setattr__(self, "_guard", float(guard))

    def apply(self, points, *, chunk_size=32768):
        """Read in RAS millimetres. Report target support without clipping target indices."""
        n = _positive_int(chunk_size, "chunk_size")
        points = _points(points)
        out = np.empty_like(points)
        ijk = np.empty_like(points)
        a = self._inverse_domain
        b = self._target
        last = np.asarray(self._indices.shape[:3])-1
        for i in range(0, len(points), n):
            p = points[i:i+n]
            x = p @ a[:3, :3].T + a[:3, 3]
            if np.any(x < -self._guard) or np.any(x > last+self._guard):
                raise ValueError("Point outside the declared trilinear domain")
            x = np.clip(x, 0., last)
            y = _interpolate(self._indices, x)
            if not self.report.preserved:
                ref = (x-self._mid) @ self._inverse_basis.T + self._reference
                y = ref + self.report.fraction*(y-ref)
            ijk[i:i+n] = y
            out[i:i+n] = y @ b[:3, :3].T + b[:3, 3]
        valid = np.all((ijk >= 0.) & (ijk <= self._upper), axis=1)
        return PullSamples(out, ijk, valid)
