"""Geometry checks for a closed, oriented hemisphere and native volume sampling."""
from dataclasses import dataclass

import nibabel as nb
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def check_mesh(vertices, faces):
    """Require an outward connected triangulated sphere. Does not test self-intersection."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all() or len(v) < 4
            or f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu"
            or not len(f) or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("Invalid vertices or triangle indices")
    f = f.astype(np.int64, copy=False)
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    edges = np.minimum(a, b)*len(v) + np.maximum(a, b)
    ix = edges.argsort()
    if (len(edges) % 2 or not np.array_equal(a[ix[::2]], b[ix[1::2]]) or
            not np.array_equal(b[ix[::2]], a[ix[1::2]]) or
            len(np.unique(edges)) != len(edges)//2):
        raise ValueError("Each edge needs exactly two opposite incidences")
    adjacency = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(len(v), len(v)))
    if (connected_components(adjacency, directed=False, return_labels=False) != 1
            or len(v)-len(edges)//2+len(f) != 2):
        raise ValueError("Unexpected topology")
    p, q, r = v[f].transpose(1, 0, 2)
    cross = np.cross(q-p, r-p)
    area = np.linalg.norm(cross, axis=1)/2
    volume = float(np.einsum("ij,ij->", p, cross)/6)
    if not np.isfinite(area).all() or (area <= 0.).any() or not volume > 0.:
        raise ValueError("Degenerate or inward mesh")
    return dict(vertices=len(v), triangles=len(f), area=float(area.sum()), volume=volume)


def nearest_sphere(source, target):
    """Diagnostic vertex correspondence. Uses normalized directions, no spatial fitting."""
    def unit(v):
        x = np.asarray(v, float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or not len(x):
            raise ValueError("Invalid sphere")
        radii = np.linalg.norm(x, axis=1)
        if np.any(radii < 1.e-8):
            raise ValueError("Invalid sphere radius")
        return x / radii[:, None]

    distance, index = cKDTree(unit(source)).query(unit(target))
    return index, np.degrees(2*np.arcsin(np.minimum(1., distance/2.)))


@dataclass
class Hemisphere:
    white: np.ndarray
    pial: np.ndarray
    faces: np.ndarray
    cortex: np.ndarray

    def validate(self):
        if self.white.shape != self.pial.shape:
            raise ValueError("Unmatched surfaces")
        if (self.cortex.shape != (len(self.white),) or self.cortex.dtype != np.bool_
                or not self.cortex.any()):
            raise ValueError("Require a nonempty cortex mask")
        inner = check_mesh(self.white, self.faces)
        outer = check_mesh(self.pial, self.faces)
        if outer["volume"] <= inner["volume"]:
            raise ValueError("Check white/pial ordering")
        return dict(white=inner, pial=outer, cortex=int(self.cortex.sum()))

    def midpoints(self, mesh_to_ras):
        """Map white/pial midpoints to scanner RAS with an explicit transform."""
        a = np.asarray(mesh_to_ras, float)
        if (a.shape != (4, 4) or not np.isfinite(a).all()
                or not np.allclose(a[3], [0, 0, 0, 1]) or np.linalg.matrix_rank(a) != 4):
            raise ValueError("Expected a nonsingular affine")
        return nb.affines.apply_affine(a, (self.white+self.pial)*.5)


def sample_frame(data, ras_to_voxel, points):
    """Trilinear diagnostic sample. Unsupported vertices are explicitly marked."""
    if data.ndim != 3:
        raise ValueError("One 3D frame required")
    coords = nb.affines.apply_affine(ras_to_voxel, points)
    if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
        raise ValueError("Unexpected coordinates")
    inside = ((coords >= 0) & (coords <= np.subtract(data.shape, 1))).all(axis=1)
    out = map_coordinates(data, coords.T, order=1, mode="constant", cval=np.nan,
                          output=np.float32, prefilter=False)
    if not np.isfinite(out[inside]).all():
        raise ValueError("Nonfinite in-bounds samples")
    return out, inside
