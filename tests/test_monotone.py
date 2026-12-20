import itertools
import unittest

import numpy as np

from warpprep.core.geometry import Grid
from warpprep.core.monotone import AdjustmentRequired, MonotonePull
from warpprep.ops import orientation


def grid_values(shape):
    return np.moveaxis(np.indices(shape, dtype=np.float32), 0, -1).copy()


def mapped(m, p):
    return p @ m[:3, :3].T + m[:3, 3]


def make(values, a=None, b=None, **kwargs):
    first = Grid(values.shape[:3], np.eye(4) if a is None else a)
    second = Grid(values.shape[:3], np.eye(4) if b is None else b)
    return MonotonePull(first, second, values, domain_space="standard",
                        target_space="image", **kwargs)


class TestMonotone(unittest.TestCase):
    def test_reflection_rejected_or_explicit(self):
        field = grid_values((3, 4, 5))
        field[..., 0] *= -1
        with self.assertRaises(ValueError):
            make(field)
        kwargs = dict(coordinate_basis=np.eye(3), refine=False)
        with self.assertRaises(AdjustmentRequired) as cm:
            make(field, **kwargs)
        self.assertFalse(cm.exception.report.preserved)
        self.assertGreater(cm.exception.report.max_node_change_mm, 1.)
        obj = make(field, allow_adjustment=True, **kwargs)
        self.assertEqual(obj.report.attempts[0].numerator, 2047)
        self.assertEqual(cm.exception.report, obj.report)
        q = grid_values(field.shape[:3]).reshape(-1, 3)
        y = obj.apply(q)
        d = np.linalg.norm(y.points-field.reshape(-1, 3), axis=1)
        self.assertAlmostEqual(obj.report.max_node_change_mm, d.max())
        self.assertTrue(np.all(np.diff(y.points.reshape(field.shape), axis=0)[..., 0] > 0.))

    def test_positive_corners_do_not_imply_a_positive_interior(self):
        # det J = (x - 1/2)^2 - 1/16.
        x, y, z = np.indices((2, 2, 2), dtype=np.float32)
        q = np.stack([x, (x-.5)*y+.25*z, .25*y+(x-.5)*z], axis=-1)
        with self.assertRaises(AdjustmentRequired):
            make(q, coordinate_basis=np.eye(3), refine=False)
        m = make(q, coordinate_basis=np.eye(3), allow_adjustment=True, refine=False)
        X = np.array([[.5, .2, .3]]) + np.eye(3)*1.e-4
        b = m.apply([[.5, .2, .3]]).points
        self.assertGreater(np.linalg.det((m.apply(X).points-b)*1.e4), 0.)

    def test_affines_and_mixed_handedness(self):
        a = np.array([[1., .25, 0., 12.], [0., 2., .5, 1.],
                      [0., 0., 1.25, -5.], [0., 0., 0., 1.]])
        b = np.diag([-1.25, 2.25, 3., 1.])
        b[:3, 3] = [-6., 8., 12.]
        field = grid_values((5, 6, 7))
        field[..., 0] = 4-field[..., 0]
        q = np.array([[0., 0., 0.], [4., 5., 6.], [.25, 1.6, 5.3], [2., 3., 4.]])
        obj = make(field, a, b)
        out = obj.apply(mapped(a, q))
        y = q.copy()
        y[:, 0] = 4.-q[:, 0]
        np.testing.assert_allclose(out.target_indices, y, rtol=0., atol=1.e-12)
        np.testing.assert_allclose(out.points, mapped(b, y), rtol=0., atol=1.e-12)
        self.assertTrue(obj.report.preserved)
        self.assertTrue(np.all(out.supported))
        with self.assertRaises(ValueError):
            make(field, a, b, coordinate_basis=np.eye(3))

    def test_arbitrary_orientation_and_support(self):
        g = grid_values((4, 5, 5))
        g[..., 0] -= .25
        r = make(g)
        pts = [[0., 0., 0.], [.25, 1., 2.], [3., 4., 4.]]
        v = r.apply(pts, chunk_size=1)
        np.testing.assert_array_equal(v.supported, [False, True, True])
        self.assertEqual(v.target_indices[0, 0], -.25)
        np.testing.assert_array_equal(v.points, r.apply(pts).points)
        self.assertEqual(r.apply(np.empty((0, 3))).points.shape, (0, 3))
        for bad in ([-.001, 1., 1.], [3., 4.00001, 4.], [np.nan, 0., 0.]):
            with self.assertRaises(ValueError):
                r.apply([bad])
        with self.assertRaises(ValueError):
            r.apply(pts, chunk_size=0)

    def test_large_expansion_and_translation(self):
        v = grid_values((4, 3, 3))*5.+8.
        r = make(v, coordinate_basis=np.eye(3))
        self.assertTrue(r.report.preserved)
        self.assertEqual(r.report.max_node_change_mm, 0.)
        np.testing.assert_allclose(r.apply([[1., 2., 1.5]]).points, [[13., 18., 15.5]])

    def test_refined_basis_preserves_rotation(self):
        q = grid_values((3, 3, 3))
        q[..., :2] = np.stack([-q[..., 1], q[..., 0]], axis=-1)
        with self.assertRaises(AdjustmentRequired):
            make(q, coordinate_basis=np.eye(3), refine=False)
        obj = make(q, coordinate_basis=np.eye(3))
        self.assertTrue(obj.report.preserved)
        self.assertGreater(len(obj.report.attempts), 1)
        self.assertEqual(obj.report.attempts[0].failed_corners, 64)
        np.testing.assert_allclose(obj.apply([[.5, .75, 1.1]]).points,
                                   [[-.75, .5, 1.1]], rtol=0., atol=1.e-13)

    def test_aliased_storage(self):
        v = grid_values((4, 4, 4))
        basis = np.eye(3)
        obj = make(v, coordinate_basis=basis)
        v[:] = np.nan
        basis[:] = 0.
        with self.assertRaises(ValueError):
            obj._indices.flags.writeable = True
        pts = [[1., 2., 3.]]
        np.testing.assert_array_equal(obj.apply(pts).points, pts)

    def test_reject_invalid_inputs(self):
        g = grid_values((3, 3, 3))
        for scale in [17., 32.]:
            self.assertTrue(make(g*scale, coordinate_basis=np.eye(3)).report.preserved)
        for v in [g.astype(np.float64), g*2049., np.full_like(g, np.inf), g[:1], np.zeros_like(g)]:
            with self.assertRaises(ValueError):
                make(v)
        for c in [np.eye(2), np.diag([1., 1., 0.]), 17*np.eye(3), np.eye(3)*np.nan]:
            with self.assertRaises(ValueError):
                make(g, coordinate_basis=c)
        for k in ("refine", "allow_adjustment"):
            with self.assertRaises(TypeError):
                make(g, **{k: 1})
        with self.assertRaises(ValueError):
            make(g, backend="unknown")
        with self.assertRaises(ValueError):
            MonotonePull(Grid((2, 3, 3), np.eye(4)), Grid((3, 3, 3), np.eye(4)), g,
                         domain_space="a", target_space="b")
        with self.assertRaises(ValueError):
            make(g*33., coordinate_basis=np.eye(3), allow_adjustment=True)

    def test_integer_boundary_and_reversed_layout(self):
        c = np.eye(3, dtype=np.int64)*orientation.UNIT
        q = grid_values((2, 2, 2))
        for v in [21, 22, 23]:
            x = q.copy()
            x[..., 0] *= v/(1 << 20)
            p, n, last, sites = orientation.check(x, c, "python")
            self.assertEqual(p == orientation.PARTS, v > 22)
            self.assertEqual(n, 0 if v > 22 else 8)
            self.assertEqual(last, -1 if v > 22 else 0)
            self.assertEqual(len(sites), n)
        r = make(q[::-1, ::-1], backend="python")
        self.assertTrue(r.report.preserved)
        np.testing.assert_array_equal(r.apply([[0., 0., 0.]]).points, [[1., 1., 0.]])

    def test_multilinear_nonaffine(self):
        x = grid_values((4, 5, 7))
        x[..., 1] += x[..., 0]*x[..., 2]/32
        rng = np.random.default_rng(79)
        q = rng.uniform(size=(65, 3))*[3., 4., 6.]
        expected = q.copy()
        expected[:, 1] += q[:, 0]*q[:, 2]/32.
        for b in [1, 17, 100]:
            result = make(x).apply(q, chunk_size=b)
            np.testing.assert_allclose(result.points, expected, rtol=0., atol=1.e-12)

    def test_backend_parity(self):
        g = grid_values((3, 4, 5))
        c = np.eye(3, dtype=np.int64)*orientation.UNIT
        rng = np.random.default_rng(395)
        fast = orientation.backend("auto")
        for v in (0., .005, .75, 1.75):
            for i in range(4):
                m = c+rng.integers(-300000, 300000, c.shape)
                x = (g+rng.normal(0., v, g.shape)).astype(np.float32)
                self.assertEqual(orientation.check(x, m, "python"), orientation.check(x, m, fast))
                args = dict(coordinate_basis=m/float(orientation.UNIT), allow_adjustment=True,
                            refine=False)
                a = make(x, backend="python", **args)
                b = make(x, backend=fast, **args)
                self.assertEqual(a.report.attempts, b.report.attempts)
                probes = np.array(list(itertools.product((0., .25, 1.), repeat=3)))
                np.testing.assert_array_equal(a.apply(probes).points, b.apply(probes).points)
        if fast != "native":
            with self.assertRaises(RuntimeError):
                make(g, backend="native")
