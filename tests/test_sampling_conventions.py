import importlib.util
from pathlib import Path
import tempfile
import unittest

import nibabel as nb
import numpy as np
from scipy.ndimage import map_coordinates

from warpprep import Grid
from warpprep.core.displacement import Displacement


class SamplingConventions(unittest.TestCase):
    def setUp(self):
        self.affine = np.array([[0., -2., 0., 14.], [1., 0., 0., -5.],
                                [0., 0., 3., -6.], [0., 0., 0., 1.]])
        self.grid = Grid((11, 13, 9), self.affine)
        self.u = np.zeros((*self.grid.shape, 3), np.float32)
        self.u[5, 6, 4] = (1., -2., 3.)
        self.field = Displacement(self.grid, self.u, "reference", "moving")

    def test_half_cell(self):
        ijk = np.array([[5., 6., 4.], [5.5, 6.5, 4.5], [4., 6., 4.]])
        p = nb.affines.apply_affine(self.affine, ijk)
        linear = self.field.apply(p)
        cubic = self.field.apply(p, interpolation="cubic_coordinates")
        np.testing.assert_allclose(linear[1] - p[1], self.u[5, 6, 4] / 8.)
        np.testing.assert_allclose(cubic[[0, 2]], linear[[0, 2]], atol=1.e-10)
        self.assertGreater(np.linalg.norm(cubic[1] - linear[1]), .01)

    def test_absolute_cubic_field_at_edges(self):
        ijk = np.array([[0., 0., 0.], [.5, .5, .5], [9.75, 11., 7.25], [10., 12., 8.]])
        p = nb.affines.apply_affine(self.affine, ijk)
        full = np.indices(self.grid.shape, dtype=float).reshape(3, -1).T
        absolute = nb.affines.apply_affine(self.affine, full).reshape(self.u.shape) + self.u
        expected = np.stack([map_coordinates(a, ijk.T, order=3, mode="constant")
                             for a in np.moveaxis(absolute, -1, 0)], axis=-1)
        actual = self.field.apply(p, interpolation="cubic_coordinates")
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1.e-10)
        self.assertEqual(np.count_nonzero(self.u), 3)
        for rule in ("linear_displacement", "cubic_coordinates"):
            with self.assertRaises(ValueError):
                self.field.apply([[-500., 0., 0.]], interpolation=rule)
        with self.assertRaises(ValueError):
            self.field.apply(p, interpolation="ambiguous")

    @unittest.skipUnless(importlib.util.find_spec("nitransforms"), "Requires nitransforms")
    def test_type_one_lta_direction(self):
        import nitransforms as nt

        image = nb.Nifti1Image(np.zeros(self.grid.shape, np.float32), self.affine)
        pull = np.array([[0., -1., 0., 2.], [1., 0., 0., -3.],
                         [0., 0., 1., 4.], [0., 0., 0., 1.]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.lta"
            nt.linear.Affine(pull, reference=image).to_filename(str(path), fmt="lta", moving=image)
            lines = [v.split("#")[0].strip() for v in path.read_text().splitlines()]
            kind = next(v for v in lines if v.startswith("type"))
            self.assertEqual(int(kind.split("=")[1]), 1)
            start = lines.index("1 4 4") + 1
            raw = np.loadtxt(lines[start:start + 4])
            loaded = nt.linear.load(str(path), fmt="lta").matrix
        np.testing.assert_allclose(loaded, pull, atol=1.e-6)
        np.testing.assert_allclose(loaded @ raw, np.eye(4), atol=1.e-6)
        self.assertGreater(np.max(np.abs(raw - loaded)), 1.)
