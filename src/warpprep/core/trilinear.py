"""Optional global injectivity check and inverse queries for trilinear fields."""
from dataclasses import dataclass
from enum import IntEnum
from numbers import Integral, Real

import numpy as np

from .displacement import Displacement
from .geometry import Grid
from ..ops import inverse as _ops

_MU = 1.e-5


class InverseStatus(IntEnum):
    CONVERGED = 0
    OUTSIDE_BOUNDS = 1
    STALLED = 2
    ITERATION_LIMIT = 3


@dataclass(frozen=True, slots=True)
class Verification:
    """Outcome for all incident corners in the closed source box."""

    status: str
    backend: str
    cells: int
    failed_cells: int
    reversed_cells: int
    min_corner_det: float
    min_leading_minors: tuple[float, float, float]
    preconditioner: tuple[tuple[float, ...], ...]
    scans: int
    margin: float = _MU

    @property
    def certified(self):
        return self.status == "certified"


@dataclass(frozen=True, slots=True, eq=False)
class InverseResult:
    """Source points in RAS mm, one status, forward residual and step count per query."""

    points: np.ndarray
    status: np.ndarray
    residual_mm: np.ndarray
    iterations: np.ndarray

    @property
    def converged(self):
        return self.status == InverseStatus.CONVERGED


def _positive_int(n, name):
    if isinstance(n, bool) or not isinstance(n, Integral) or not 1 <= n <= 2**31-1:
        raise ValueError(f"{name} must be a positive 32-bit integer")
    return int(n)


def _real(array, name, limit):
    a = np.asarray(array)
    if a.dtype.kind not in "fiu" or a.dtype.itemsize > 8:
        raise ValueError(f"Expected real values for {name}")
    if a.size and not (-limit <= a.min() and a.max() <= limit):
        raise ValueError(f"Invalid or out-of-range values for {name}")
    return a


def _points(points):
    p = _real(points, "points", 1.e9)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("Expected (N, 3) RAS points")
    return np.asarray(p, dtype=np.float64)


def _freeze(a):
    """Make a private C-order snapshot backed by immutable memory."""
    data = np.asarray(a, dtype=np.float64).tobytes(order="C")
    return np.frombuffer(data, np.float64).reshape(a.shape)


def _usable(a):
    s = np.linalg.svd(a, compute_uv=False)
    return 1.e-4 <= s[-1] and s[0] <= 1.e4 and s[0] <= 1.e4*s[-1]


def _affine(a, *, grid=False):
    mat = np.array(_real(a, "affine", 1.e6), dtype=np.float64, copy=True)
    if mat.shape != (4, 4) or not np.array_equal(mat[3], [0, 0, 0, 1]):
        raise ValueError("Expected a homogeneous 4 by 4 affine")
    if not _usable(mat[:3, :3]) or (not grid and np.linalg.det(mat[:3, :3]) <= 0):
        raise ValueError("Invalid affine scale, conditioning or orientation")
    return mat


def _estimate(values, basis, origin):
    # The fit seeds the inverse and the coordinate search. It never alters F.
    ijk = np.stack(np.meshgrid(*[
        np.linspace(0, n-1, min(25, n), dtype=int) for n in values.shape[:3]
    ], indexing="ij"), axis=-1).reshape(-1, 3)
    x = ijk @ basis.T + origin
    y = x + values[tuple(ijk.T)]
    a = np.eye(4)
    linear = np.linalg.lstsq(x-x.mean(0), y-y.mean(0), rcond=None)[0].T
    if _usable(linear) and np.linalg.det(linear) > 0:
        a[:3, :3] = linear
    a[:3, 3] = y.mean(0) - a[:3, :3] @ x.mean(0)
    return a


def _refit(p, values, basis, failed):
    """Find a nearby output coordinate system using separating eigenvectors."""
    indices = np.column_stack(np.unravel_index(failed, np.array(values.shape[:3])-1))
    k = np.concatenate([_ops._corner_columns(values, basis, indices, corner)
                        for corner in _ops._CORNERS])
    w = p @ k @ np.linalg.inv(basis)
    return _adjusted_coordinates(w, p)


def _adjusted_coordinates(w, p):
    """Seek a small left correction for derivative samples already in the p basis."""
    from scipy.optimize import LinearConstraint, minimize

    q = np.eye(3)
    identity = q.ravel().copy()
    rows = []

    def objective(t):
        r = t - identity
        return .5*np.dot(r, r), r

    for _ in range(24):
        a = q @ w
        lam, vec = np.linalg.eigh(.5*(a+a.swapaxes(1, 2)))
        need = lam[:, 0] < .01 - 1.e-8
        if not need.any():
            result = q @ p
            if _usable(result) and np.linalg.det(result)*np.linalg.det(p) > 0:
                return result
            break
        v = vec[need, :, 0]
        d = np.einsum("nij,nj->ni", w[need], v)
        rows.append(np.einsum("ni,nj->nij", v, d).reshape(-1, 9))
        if sum(map(len, rows)) > 8192:
            break
        constraints = LinearConstraint(np.vstack(rows), .01, np.inf)
        fit = minimize(objective, q.ravel(), jac=True, method="SLSQP",
                       constraints=[constraints], options={"ftol": 1.e-12, "maxiter": 128})
        if not fit.success or not np.linalg.norm(fit.x-identity) <= .5:
            break
        q = fit.x.reshape(3, 3)
    return None


def _verify(values, basis, p, backend, block_size, magnitude, refine):
    size = np.array(values.shape[:3])-1
    known = np.empty(0, np.int64)
    active = p
    for scans in range(1, 6):
        mins, counts, failed = _ops._scan(
            values, basis, active, _MU, backend, block_size, magnitude)
        invalid, reversed_cells = map(int, counts)
        status = "reversed" if reversed_cells else "inconclusive" if invalid else "certified"
        report = Verification(status, backend, int(size.prod()), invalid, reversed_cells,
                              float(mins[3]), tuple(map(float, mins[:3])),
                              tuple(tuple(map(float, row)) for row in active), scans)
        if (not refine or status != "inconclusive" or scans == 5
                or invalid > _ops._CAPACITY):
            break
        known = np.union1d(known, failed)
        if len(known) > _ops._CAPACITY:
            break
        try:
            proposal = _refit(p, values, basis, known)
        except np.linalg.LinAlgError:
            break
        if proposal is None or np.array_equal(proposal, active):
            break
        active = proposal
    return report


def _bounds(values, basis, origin):
    # Certified F maps interior points to interior points of its image.
    # Each component restricted to a boundary face is piecewise bilinear.
    lo = np.full(3, np.inf)
    hi = -lo
    size = values.shape[:3]
    for axis, n in enumerate(size):
        for side in (0, n-1):
            face = tuple(m if j != axis else 1 for j, m in enumerate(size))
            count = int(np.prod(face))
            for start in range(0, count, 32768):
                flat = np.arange(start, min(start+32768, count))
                index = np.column_stack(np.unravel_index(flat, face))
                index[:, axis] = side
                y = index @ basis.T + origin + values[tuple(index.T)]
                lo = np.minimum(lo, y.min(axis=0))
                hi = np.maximum(hi, y.max(axis=0))
    return lo, hi


@dataclass(frozen=True, init=False, slots=True, eq=False, repr=False)
class VerifiedTrilinear:
    """Snapshot with an explicit verification outcome. Check report.certified first."""

    source_space: str
    target_space: str
    report: Verification
    _values: np.ndarray
    _basis: np.ndarray
    _origin: np.ndarray
    _seed: np.ndarray
    _bounds_mm: tuple | None
    _guard: float

    def __init__(self, field, *, initial=None, preconditioner=None, refine=True,
                 backend="auto", block_size=32768):
        """Check a 3-D Displacement using physical RAS millimetres.

        initial is a source-to-target affine used only to seed the inverse.
        Without an explicit positive-determinant 3x3 preconditioner, its
        inverse linear part also seeds the monotonicity test. Set refine=False
        to test exactly one coordinate system. No returned points use that
        preconditioner as a spatial transform.
        """
        block_size = _positive_int(block_size, "block_size")
        backend = _ops._backend(backend)
        if not isinstance(refine, bool):
            raise ValueError("refine must be a boolean")
        if not isinstance(field, Displacement) or not isinstance(field.domain, Grid):
            raise TypeError("Expected a Displacement on a Grid")
        for name in (field.source_space, field.target_space):
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Supply both coordinate space names")
        a = _affine(field.domain.affine, grid=True)
        basis, origin = _freeze(a[:3, :3]), _freeze(a[:3, 3])
        shape = field.domain.shape
        if min(shape) < 2 or np.max(np.abs(basis) @ np.asarray(shape)) > 1.e7:
            raise ValueError("Invalid field extent")
        data = _real(field.values, "displacement", 1.e6)
        if data.shape != (*shape, 3):
            raise ValueError("Expected one displacement vector per voxel")
        values = _freeze(data)
        magnitude = float(np.maximum(abs(values.min()), abs(values.max())))
        if not magnitude <= 1.e6:
            raise ValueError("Invalid displacement snapshot")
        seed = _estimate(values, basis, origin) if initial is None else _affine(initial)
        if preconditioner is None:
            p = np.linalg.inv(seed[:3, :3])
        else:
            p = np.array(_real(preconditioner, "preconditioner", 1.e4),
                         dtype=np.float64, copy=True)
            if p.shape != (3, 3) or not _usable(p) or np.linalg.det(p) <= 0:
                raise ValueError("Expected a well-conditioned, positive determinant 3x3 matrix")
        report = _verify(values, basis, p, backend, block_size, magnitude, refine)
        bounds = _bounds(values, basis, origin) if report.certified else None
        guard = 128.*np.finfo(float).eps*(1. + magnitude + np.abs(origin).max()
                                          + (np.abs(basis) @ np.asarray(shape)).max())
        object.__setattr__(self, "source_space", field.source_space)
        object.__setattr__(self, "target_space", field.target_space)
        object.__setattr__(self, "report", report)
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_basis", basis)
        object.__setattr__(self, "_origin", origin)
        object.__setattr__(self, "_seed", _freeze(np.linalg.inv(seed)))
        object.__setattr__(self, "_bounds_mm", None if bounds is None else tuple(
            _freeze(b) for b in bounds))
        object.__setattr__(self, "_guard", float(guard))

    def apply(self, points, *, chunk_size=32768):
        """Evaluate the snapshot within the closed source box."""
        n = _positive_int(chunk_size, "chunk_size")
        x = _points(points)
        out = np.empty_like(x)
        inv = np.linalg.inv(self._basis)
        upper = np.array(self._values.shape[:3])-1
        slack = self._guard*np.linalg.norm(inv, ord=np.inf)
        for start in range(0, len(x), n):
            rows = slice(start, start+n)
            pos = (x[rows]-self._origin) @ inv.T
            if np.any(pos < -slack) or np.any(pos > upper+slack):
                raise ValueError("Point outside the field domain")
            pos = np.clip(pos, 0., upper)
            out[rows] = _ops._evaluate(self._values, self._basis, pos, -self._origin)[0]
        return out

    def inverse(self, points, *, tolerance_mm=1.e-6, max_iterations=40, chunk_size=32768):
        """Estimate source points for target RAS coordinates. Failed rows have NaN points.

        tolerance_mm is a forward residual threshold. OUTSIDE_BOUNDS means
        excluded by the axis-aligned image bounds. Other failures leave
        image membership unresolved.
        """
        if not self.report.certified:
            raise RuntimeError("Inverse requires a certified field")
        n = _positive_int(chunk_size, "chunk_size")
        limit = _positive_int(max_iterations, "max_iterations")
        if (isinstance(tolerance_mm, bool) or not isinstance(tolerance_mm, Real)
                or not 0 < tolerance_mm < np.inf):
            raise ValueError("Expected a finite positive tolerance in mm")
        tol = float(tolerance_mm)
        y = _points(points)
        out = np.full(y.shape, np.nan)
        status = np.full(len(y), InverseStatus.OUTSIDE_BOUNDS, np.int32)
        errors = np.full(len(y), np.nan)
        steps = np.zeros(len(y), np.int32)
        low, high = self._bounds_mm
        inv = np.linalg.inv(self._basis)
        for start in range(0, len(y), n):
            block = y[start:start+n]
            keep = np.all((block >= low-self._guard) & (block <= high+self._guard), axis=1)
            ids = np.flatnonzero(keep)+start
            if not len(ids):
                continue
            targets = y[ids]
            x = targets @ self._seed[:3, :3].T + self._seed[:3, 3]
            pos = np.ascontiguousarray((x-self._origin) @ inv.T)
            relative = np.ascontiguousarray(targets-self._origin)
            st, iters, err = _ops._solve(self._values, self._basis, pos, relative,
                                         tol, min(self._guard, tol), limit, self.report.backend)
            ok = st == InverseStatus.CONVERGED
            out[ids[ok]] = pos[ok] @ self._basis.T + self._origin
            status[ids], steps[ids], errors[ids] = st, iters, err
        return InverseResult(out, status, errors, steps)


def verify_trilinear(field, **kwargs):
    """Build a VerifiedTrilinear snapshot. This check is always opt-in."""
    return VerifiedTrilinear(field, **kwargs)
