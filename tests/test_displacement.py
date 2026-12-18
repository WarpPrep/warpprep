import unittest

import nibabel as nb
import numpy as np

from warpprep import Grid
from warpprep.core.displacement import Displacement


class TestDisplacement(unittest.TestCase):
    def test_nontrivial_grid(self):
        grid = Grid((7, 8, 9), [[0, -2, 0, 8], [0, 0, 1.2, -4.8],
                                [3.1, 0, 0, -9.3], [0, 0, 0, 1]])
        indices = np.moveaxis(np.indices(grid.shape), 0, -1)
        coords = nb.affines.apply_affine(grid.affine, indices)
        a = np.array([[1., .2, 0.], [.03, 1., .1], [0., .1, 1.2]])

        def field(matrix, src, dst):
            return Displacement(grid, coords @ matrix.T - coords, src, dst)

        f = field(a, "native", "atlas")
        r = field(np.linalg.inv(a), "atlas", "native")
        pts = np.array([[0., .4, -.5], [1., 1., 1.]])
        np.testing.assert_allclose(f.apply(pts), pts @ a.T, atol=1e-6)
        np.testing.assert_allclose(f.roundtrip_error(r, pts), 0, atol=1e-6)
        for size in [1, 3, 8]:
            np.testing.assert_allclose(f.jacobian(size), np.linalg.det(a), atol=1e-6)
        with self.assertRaises(ValueError):
            f.roundtrip_error(f, pts)
        with self.assertRaises(ValueError):
            f.apply([[0, 0, 1000]])

    def test_folds(self):
        grid = Grid((3, 3, 3), np.eye(4))
        values = np.zeros((3, 3, 3, 3))
        values[..., 0] = -2*np.indices(grid.shape)[0]
        f = Displacement(grid, values, "a", "b")
        np.testing.assert_allclose(f.jacobian(), -1.)

    def test_lps_components_and_singleton_axis(self):
        import tempfile
        from pathlib import Path
        values = np.zeros((4, 5, 6, 1, 3), dtype=np.float32)
        values[:] = [1., 2., 3.]
        affine = np.diag([-1., 2., 1., 1.])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "field.nii.gz"
            nb.save(nb.Nifti1Image(values, affine), path)
            opts = dict(source_space="image", target_space="atlas")
            f = Displacement.load(path, convention="LPS", **opts)
            p = np.array([[-2., 2., 1.]])
            np.testing.assert_allclose(f.apply(p), [[-3., 0., 4.]])
            with self.assertRaises(ValueError):
                Displacement.load(path, convention="unknown", **opts)
            values[0, 0, 0, 0, 0] = np.nan
            nb.save(nb.Nifti1Image(values, affine), path)
            with self.assertRaises(ValueError):
                Displacement.load(path, **opts)
