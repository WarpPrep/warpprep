import itertools
import unittest
from dataclasses import FrozenInstanceError

import numpy as np
from scipy.ndimage import map_coordinates

from warpprep import Grid
from warpprep.core.displacement import Displacement
from warpprep.core.trilinear import InverseStatus, verify_trilinear
from warpprep.ops import inverse


BACKENDS = ["numpy"] + (["native"] if inverse._library() is not None else [])


def affine_map(a, shape, matrix, shift=(0, 0, 0)):
    grid = Grid(shape, a)
    ijk = np.moveaxis(np.indices(shape), 0, -1)
    x = ijk @ a[:3, :3].T + a[:3, 3]
    return Displacement(grid, x @ np.asarray(matrix).T + shift - x, "source", "target")


def nonlinear(seed=890):
    rng = np.random.default_rng(seed)
    a = np.array([[.02, -1.2, 0, 12], [1.6, 0, .3, 3], [.18, .1, -2, -4], [0, 0, 0, 1.]])
    shape = (8, 9, 7)
    u = rng.uniform(-.08, .08, (*shape, 3)) + np.array([1.2, -3., .9])
    field = Displacement(Grid(shape, a), u, "left", "right")
    q = np.vstack((rng.uniform(0, np.array(shape)-1, (509, 3)),
                   np.array(list(itertools.product(*[(0, n-1) for n in shape])))))
    x = q @ a[:3, :3].T + a[:3, 3]
    y = x + np.column_stack([map_coordinates(v, q.T, order=1) for v in np.rollaxis(u, 3)])
    return field, x, y


class TestTrilinear(unittest.TestCase):
    def test_affine_positive_orientation(self):
        m = np.array([[0., -1., .4], [1., 0., .2], [0., 0., .9]])
        shift = [7, -3, 1]
        for backend, z in itertools.product(BACKENDS, (2.1, -2.1)):
            with self.subTest(backend=backend, z=z):
                a = np.array([[.4, -1., 0., 7], [2, 0., .2, -3], [.1, .2, z, -1],
                              [0., 0., 0., 1.]])
                f = affine_map(a, (4, 7, 5), m, shift)
                w = verify_trilinear(f, backend=backend, block_size=7)
                self.assertTrue(w.report.certified)
                self.assertEqual(w.report.cells, 72)
                self.assertEqual(w.report.backend, backend)
                self.assertEqual(w.report.failed_cells, 0)
                self.assertAlmostEqual(w.report.min_corner_det, .9)
                x = np.array([[0., 0., 0.], [3, 6, 4], [1.8, 1., 2.]]) @ a[:3, :3].T + a[:3, 3]
                target = x @ m.T + shift
                np.testing.assert_allclose(w.apply(x), target, atol=1.e-12)
                result = w.inverse(target)
                self.assertTrue(result.converged.all())
                np.testing.assert_allclose(x, result.points, atol=1.e-11)

    def test_nonlinear_inverse_all_corners_and_chunks(self):
        f, x, y = nonlinear()
        records = []
        for backend in BACKENDS:
            w = verify_trilinear(f, backend=backend, block_size=13)
            self.assertTrue(w.report.certified)
            np.testing.assert_allclose(w.apply(x, chunk_size=19), y, atol=1.e-12)
            inv = w.inverse(y, tolerance_mm=1.e-10, chunk_size=29)
            self.assertTrue(inv.converged.all())
            self.assertTrue((inv.iterations > 0).any())
            np.testing.assert_allclose(inv.points, x, rtol=0, atol=2.e-10)
            residual = np.linalg.norm(f.apply(inv.points)-y, axis=1)
            np.testing.assert_allclose(inv.residual_mm, residual, rtol=0, atol=2.e-13)
            records.append(w.report)
        np.testing.assert_allclose(records[0].min_leading_minors, records[-1].min_leading_minors)
        self.assertAlmostEqual(records[0].min_corner_det, records[-1].min_corner_det)

    def test_known_orientation_reversal(self):
        for backend in BACKENDS:
            f = affine_map(np.eye(4), (5, 4, 3), np.eye(3))
            # The x coordinates of successive planes become 0, 1, 2, 1, 4.
            f.values[3, ..., 0] = -2.
            w = verify_trilinear(f, backend=backend, block_size=5)
            self.assertEqual(w.report.status, "reversed")
            self.assertEqual(w.report.reversed_cells, 6)
            self.assertAlmostEqual(w.report.min_corner_det, -1.)
            with self.assertRaises(RuntimeError):
                w.inverse([[1., 2., 1.]])

    def test_corner_determinants_alone_cannot_certify(self):
        # All eight corner determinants are positive, yet an edge folds.
        v = np.array([[.75, .25, 1], [.75, -.75, 1.75], [1, .25, .75],
                      [-.75, .5, 2], [.5, -.25, -1], [1.75, -.25, .75],
                      [1.5, 1.75, -.75], [2, 0., 1.25]]).reshape(2, 2, 2, 3)
        k = np.stack([(v[1, 0]-v[0, 0]).mean(0), (v[0, 1]-v[0, 0]).mean(0),
                      v[0, 0, 1]-v[0, 0, 0]], axis=1)
        self.assertLess(np.linalg.det(k), 0.)
        u = v - np.moveaxis(np.indices((2, 2, 2)), 0, -1)
        f = Displacement(Grid((2, 2, 2), np.eye(4)), u, "x", "y")
        for backend in BACKENDS:
            result = verify_trilinear(f, backend=backend)
            self.assertAlmostEqual(result.report.min_corner_det, .125)
            self.assertEqual(result.report.status, "inconclusive")
            self.assertEqual(result.report.reversed_cells, 0)

    def test_refinement_changes_only_verification_coordinates(self):
        for backend in BACKENDS:
            f = affine_map(np.eye(4), (3, 2, 3), [[1., 2.1, 0], [0, 1., 0], [0, 0, 1.]])
            one = verify_trilinear(f, backend=backend, preconditioner=np.eye(3), refine=False)
            self.assertEqual(one.report.status, "inconclusive")
            self.assertEqual(one.report.failed_cells, 4)
            self.assertEqual(one.report.scans, 1)
            two = verify_trilinear(f, backend=backend, preconditioner=np.eye(3))
            self.assertTrue(two.report.certified)
            self.assertGreater(two.report.scans, 1)
            self.assertGreater(np.linalg.det(two.report.preconditioner), 0.)
            self.assertTrue(all(m > 0 for m in two.report.min_leading_minors))
            x = [[1., .3, 0.]]
            np.testing.assert_array_equal(one.apply(x), two.apply(x))
            np.testing.assert_allclose(two.inverse(one.apply(x)).points, x, atol=1.e-12)

    def test_no_silent_edge_substitution(self):
        f = affine_map(np.eye(4), (4, 4, 4), [[1., 1, 0], [0, 1., 0], [0, 0, 1.]])
        for backend in BACKENDS:
            w = verify_trilinear(f, backend=backend)
            # Both points with x < y lie inside the AABB and outside the image.
            y = [[-1., 2., 1.], [1., 2., 1.], [2.-1.e-8, 2., 1.], [2., 2., 1.]]
            result = w.inverse(y, chunk_size=1)
            self.assertEqual(result.status[0], InverseStatus.OUTSIDE_BOUNDS)
            self.assertTrue(np.isnan(result.residual_mm[0]))
            np.testing.assert_array_equal(result.converged, [False, False, False, True])
            self.assertTrue(np.isnan(result.points[:3]).all())
            self.assertTrue((result.residual_mm[1:3] > 0.).all())
            np.testing.assert_allclose(result.points[3], [0., 2., 1.], atol=1.e-12)
            with self.assertRaises(ValueError):
                w.apply([[-.001, 1., 2.]])

    def test_explicit_affine_seed(self):
        f, x, y = nonlinear()
        for backend in BACKENDS:
            seed = np.eye(4)
            seed[:3, 3] = [1., -3., 1.]
            checked = verify_trilinear(f, initial=seed, backend=backend)
            seed[:] = np.nan
            np.testing.assert_allclose(checked.inverse(y).points, x, rtol=0., atol=2.e-6)

    def test_limit_and_empty_inputs(self):
        f, x, y = nonlinear(905)
        for backend in BACKENDS:
            w = verify_trilinear(f, backend=backend)
            result = w.inverse(y, max_iterations=1, tolerance_mm=1.e-12)
            self.assertTrue((result.status == InverseStatus.ITERATION_LIMIT).any())
            self.assertTrue(np.isnan(result.points[~result.converged]).all())
            self.assertEqual(w.inverse(x[:0]).points.shape, (0, 3))
            self.assertEqual(w.apply(x[:0]).shape, (0, 3))

    def test_snapshot(self):
        f, x, y = nonlinear()
        w = verify_trilinear(f)
        f.values[:] = np.nan
        f.source_space = "changed"
        f.domain.affine.flags.writeable = True
        f.domain.affine[:] = 0.
        self.assertEqual(w.source_space, "left")
        np.testing.assert_allclose(w.apply(x), y, atol=1.e-12)
        np.testing.assert_allclose(w.inverse(y).points, x, rtol=0., atol=2.e-6)
        with self.assertRaises(FrozenInstanceError):
            w.report = None
        with self.assertRaises(FrozenInstanceError):
            w.report.status = "changed"

    def test_invalid_inputs(self):
        f, x, y = nonlinear()
        w = verify_trilinear(f)
        for data in ([[np.nan, 0., 1.]], [1., 2., 3.], [[1j, 0, 0]], [[np.inf]*3]):
            for method in (w.inverse, w.apply):
                with self.assertRaises(ValueError):
                    method(data)
        for kwargs in (dict(backend="other"), dict(block_size=0), dict(refine="yes"),
                       dict(preconditioner=np.diag([1., 1., -1.])), dict(initial=np.eye(3)),
                       dict(initial=np.diag([1., 1., 1.e-9, 1.])),
                       dict(preconditioner=np.zeros((3, 3)))):
            with self.assertRaises(ValueError):
                verify_trilinear(f, **kwargs)
        for kwargs in (dict(max_iterations=-1), dict(chunk_size=1.2),
                       dict(tolerance_mm=0.), dict(tolerance_mm=np.nan)):
            with self.assertRaises(ValueError):
                w.inverse(y, **kwargs)
        if "native" not in BACKENDS:
            with self.assertRaises(RuntimeError):
                verify_trilinear(f, backend="native")
        with self.assertRaises(ValueError):
            verify_trilinear(affine_map(np.eye(4), (3, 1, 2), np.eye(3)))
        f.values[0, 0, 0, 0] = np.inf
        with self.assertRaises(ValueError):
            verify_trilinear(f)
        f.values = x
        with self.assertRaises(ValueError):
            verify_trilinear(f)

    def test_large_constant_translation(self):
        delta = [1.e5, -1.e5, 5.e4]
        f = affine_map(np.eye(4), (3, 4, 5), np.eye(3), delta)
        for backend in BACKENDS:
            w = verify_trilinear(f, backend=backend)
            self.assertTrue(w.report.certified)
            np.testing.assert_allclose(w.inverse([delta]).points, 0., atol=1.e-9)

    def test_reversal_can_be_invisible_to_centered_differences(self):
        f = affine_map(np.eye(4), (4, 3, 3), np.eye(3))
        f.values[2, ..., 0] = -1.4
        self.assertGreater(f.jacobian().min(), 0.)
        for backend in BACKENDS:
            w = verify_trilinear(f, backend=backend)
            self.assertEqual(w.report.status, "reversed")
            self.assertEqual(w.report.reversed_cells, 4)
            self.assertAlmostEqual(w.report.min_corner_det, -.4)

    def test_rank_deficiency(self):
        for backend in BACKENDS:
            f = affine_map(np.eye(4), (4, 3, 2), np.diag([1., 0., 1.]))
            w = verify_trilinear(f, backend=backend)
            self.assertEqual(w.report.status, "inconclusive")
            self.assertEqual(w.report.min_corner_det, 0.)
            self.assertFalse(w.report.certified)
