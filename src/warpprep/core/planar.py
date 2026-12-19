"""Fixed-boundary relaxation of a triangular cortical chart. Research use only."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu


@dataclass(frozen=True)
class ChartResult:
    xy: np.ndarray
    area_ratio: np.ndarray
    stretch_ratio: np.ndarray
    energy: tuple[float, ...]
    step_sizes: tuple[float, ...]


def _det(x):
    return x[:, 0, 0]*x[:, 1, 1] - x[:, 0, 1]*x[:, 1, 0]


def _disk(vertices, faces, xy):
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3
            or xy.shape != (len(vertices), 2) or not np.isfinite(vertices).all()
            or not np.isfinite(xy).all() or np.max(np.abs(xy)) > 1):
        raise ValueError("Expected finite vertices and coordinates in the unit square [-1,1]^2")
    n = len(vertices)
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or not len(faces) or faces.min() < 0 or faces.max() >= n):
        raise ValueError("Invalid triangle indices")
    f = faces.astype(np.int64, copy=False)
    a = f.ravel()
    b = np.roll(f, -1, axis=1).ravel()
    keys = np.minimum(a, b)*n + np.maximum(a, b)
    order = keys.argsort()
    _, start, counts = np.unique(keys[order], return_index=True, return_counts=True)
    if (counts > 2).any() or n-len(counts)+len(f) != 1 or (a == b).any():
        raise ValueError("Expected a triangulated disk")
    pairs = start[counts == 2]
    first, second = order[pairs], order[pairs+1]
    if not (np.array_equal(a[first], b[second]) and np.array_equal(a[second], b[first])):
        raise ValueError("Inconsistent edge orientation")
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected or unused vertices")
    border = order[start[counts == 1]]
    edges = dict(zip(a[border], b[border]))
    if len(edges) != len(border) or len(edges) < 3 or set(edges) != set(edges.values()):
        raise ValueError("Expected a simple boundary")
    ring = [a[border[0]]]
    for _ in range(len(edges)-1):
        ring.append(edges[ring[-1]])
    if len(set(ring)) != len(edges):
        raise ValueError("Multiple boundary loops")
    points = xy[ring]
    u = np.roll(points, -1, axis=0)-points
    v = np.roll(u, -1, axis=0)
    turns = np.arctan2(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0], (u*v).sum(axis=1))
    if (abs(abs(turns.sum())-2*np.pi) > 1.e-7
            or (np.sign(turns.sum())*turns < -1.e-9).any()):
        raise ValueError("Expected a convex boundary traced once")
    return f, np.setdiff1d(np.arange(n), ring)


def _energy(jac, areas, sign, scale, need_gradient):
    # Each Jacobian stores the two output components in columns.
    d = sign*_det(jac)
    if not np.isfinite(d).all() or (d*areas <= 1.e-14*scale**2).any():
        if need_gradient:
            raise ValueError("Folded or degenerate chart")
        return np.inf
    logd = np.log(d)
    shape = np.sum(jac*jac, axis=(1, 2))/d
    # Equivalent to shape - 2, with less cancellation near a similarity.
    excess = ((jac[:, 0, 0]-sign*jac[:, 1, 1])**2
              + (jac[:, 0, 1]+sign*jac[:, 1, 0])**2)/d
    loss = areas @ (.5*logd**2 + excess)
    if not need_gradient:
        return loss
    cofactor = jac[:, ::-1, ::-1].copy()
    cofactor[:, 0, 1] *= -1
    cofactor[:, 1, 0] *= -1
    derivative = 2*jac/d[:, None, None] + cofactor*(sign*(logd-shape)/d)[:, None, None]
    return loss, derivative


def relax_chart(vertices, faces, initial, *, iterations=12):
    """Improve an existing convex disk chart without using image features.

    Supply matching native 3D vertices, integer triangles and 2D coordinates.
    All boundary vertices remain fixed. Both global orientations are accepted.
    Returned area ratios refer to normalized planar area over native area.
    No intersubject correspondences are estimated.
    """
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        raise ValueError("Expected a nonnegative iteration count")
    native = np.asarray(vertices, dtype=np.float64)
    x = np.asarray(initial, dtype=np.float64)
    f, interior = _disk(native, np.asarray(faces), x)
    tri = native[f]
    basis = tri[:, 1:] - tri[:, :1]
    areas = .5*np.linalg.norm(np.cross(basis[:, 0], basis[:, 1]), axis=1)
    if not np.isfinite(areas).all() or np.any(areas <= 0.):
        raise ValueError("Degenerate native triangles")
    plane = x[f]
    signed = .5*_det(plane[:, 1:] - plane[:, :1])
    if not (np.all(signed > 1.e-14) or np.all(signed < -1.e-14)):
        raise ValueError("Folded or degenerate initial chart")
    sign = np.sign(signed[0])
    scale = np.sqrt(areas.sum()/abs(signed.sum()))
    d0 = sign*signed*scale**2/areas
    try:
        local = np.linalg.inv(np.linalg.cholesky(basis @ basis.swapaxes(1, 2)))
    except np.linalg.LinAlgError as exc:
        raise ValueError("Ill-conditioned native triangle") from exc
    operator = local @ np.array([[-1., 1., 0.], [-1., 0., 1.]])
    transpose = operator.swapaxes(1, 2)
    y = x*scale
    history, steps = [], []
    factor = None
    for k in range(iterations+1):
        jac = operator @ y[f]
        loss, deriv = _energy(jac, areas, sign, scale, True)
        if not np.isfinite(loss):
            raise ValueError("Invalid chart energy")
        history.append(float(loss/areas.sum()))
        if k == iterations or not len(interior):
            break
        face_grad = (transpose @ deriv)*areas[:, None, None]
        grad = np.stack([np.bincount(f.ravel(), weights=face_grad[:, :, i].ravel(),
                                     minlength=len(x)) for i in range(2)], axis=1)
        if np.linalg.norm(grad[interior]) <= 1.e-11*np.sqrt(areas.sum()):
            break
        if factor is None:
            # The native finite element preconditioner stays fixed for all iterations.
            block = (transpose @ operator)*(areas*(1 + 1/d0))[:, None, None]
            row, col = np.repeat(f, 3, axis=1).ravel(), np.tile(f, (1, 3)).ravel()
            mat = coo_matrix((block.ravel(), (row, col)), shape=(len(x), len(x))).tocsr()
            factor = splu(mat[interior, :][:, interior].tocsc(), permc_spec="COLAMD",
                          diag_pivot_thresh=0.)
        direction = np.zeros_like(y)
        direction[interior] = factor.solve(-grad[interior])
        slope = np.sum(grad*direction)
        if not np.isfinite(slope) or slope >= 0:
            raise RuntimeError("No descent direction")
        for trial in range(33):
            step = .5**trial
            proposal = y+step*direction
            if np.max(np.abs(proposal)) > scale:
                continue
            value = _energy(operator @ proposal[f], areas, sign, scale, False)
            if value <= loss+1.e-4*step*slope:
                y = proposal
                steps.append(step)
                break
        else:
            raise RuntimeError("No feasible descent step")
    xy = x.copy()
    xy[interior] = y[interior]/scale
    d = sign*_det(jac)
    tr = (jac*jac).sum(axis=(1, 2))
    stretch = (tr + np.sqrt(np.maximum(0., tr**2-4*d**2)))/(2*d)
    return ChartResult(xy, d, stretch, tuple(history), tuple(steps))
