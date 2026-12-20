import itertools
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError

import numpy as np
from scipy.ndimage import map_coordinates

from warpprep import Grid
from warpprep.core.displacement import Displacement
from warpprep.core.layers import ContractiveChain, ContractiveStep
from warpprep.core.trilinear import InverseStatus
from warpprep.ops import layers


ENGINES = ["numpy"] + (["native"] if layers._library() is not None else [])


def make(u, a=None, source="grid", destination="grid"):
    grid = Grid(u.shape[:3], np.eye(4) if a is None else a)
    return Displacement(grid, u, source, destination)


def reference(entries, points):
    outside = np.zeros(len(points), dtype=bool)
    p = np.array(points, dtype=np.float64, copy=True)
    for field, repeat in entries:
        for _ in range(repeat):
            a = np.linalg.inv(field.domain.affine)
            q = p @ a[:3, :3].T + a[:3, 3]
            outside |= ((q < 0.) | (q > np.array(field.domain.shape)-1)).any(axis=1)
            for j in range(3):
                p[:, j] += map_coordinates(field.values[..., j], q.T, output=np.float64,
                                           order=1, mode="nearest", prefilter=False)
    return p, outside


class TestLayers(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1193)
        a = np.array([[0., -2., .25, 3.], [-1.4, .2, .03, 3.],
                      [0., .05, 1.5, -2.], [0., 0., 0., 1.]])
        b = np.array([[1.3, .03, .08, -4.], [.2, 1., 0., -3.],
                      [0., 0., 1.2, -2.], [0., 0., 0., 1.]])
        u = make(rng.normal(scale=.023, size=(6, 4, 5, 3)).astype("f4"), a)
        v = make(rng.normal(scale=.013, size=(7, 7, 8, 3)), b)
        self.entries = [(u, 2), (v, 5)]
        self.steps = [ContractiveStep(f, repetitions=n) for f, n in self.entries]
        self.p = rng.uniform(-2.8, 3., size=(314, 6))[::2, ::2]

    def test_ordered_maps_and_chunking(self):
        p = self.p
        ref, outside = reference(self.entries, p)
        self.assertTrue(outside.any() and (~outside).any())
        wrong, _ = reference(list(reversed(self.entries)), p)
        self.assertGreater(np.max(np.abs(wrong-ref)), .0001)
        for engine in ENGINES:
            chain = ContractiveChain(iter(self.steps), backend=engine)
            self.assertEqual(chain.total_steps, 7)
            a = chain.apply(p, chunk_size=13)
            np.testing.assert_allclose(a.points, ref, rtol=0., atol=1.e-13)
            np.testing.assert_array_equal(a.extrapolated, outside)
            np.testing.assert_array_equal(a.points, chain.apply(p).points)
            inv = chain.inverse(ref, chunk_size=17, tolerance_mm=1.e-8)
            self.assertTrue(inv.converged.all())
            np.testing.assert_array_equal(inv.extrapolated, outside)
            np.testing.assert_allclose(inv.points, p, rtol=0, atol=1.e-8)
            self.assertLessEqual(float(inv.residual_mm.max()), 1.e-8)
            self.assertTrue((inv.iterations >= 7).all())

    def test_snapshot_and_threaded_readers(self):
        for field, _ in self.entries:
            field.values[...] = 0.
        for engine in ENGINES:
            chain = ContractiveChain(self.steps, backend=engine)
            p = self.p.copy()
            before = chain.apply(p).points
            self.assertGreater(np.linalg.norm(before-p), .01)
            with ThreadPoolExecutor(3) as pool:
                for job in pool.map(chain.apply, [p]*5):
                    np.testing.assert_array_equal(before, job.points)
            np.testing.assert_array_equal(p, self.p)
            with self.assertRaises(FrozenInstanceError):
                chain.steps = ()
            with self.assertRaises(ValueError):
                chain.steps[0]._values.setflags(write=True)

    def test_closed_endpoints_and_intermediate_escape(self):
        u = np.zeros((3, 4, 3, 3))
        u[..., 0] = 1.
        p = np.array([[0., 0., 0.], [2., 3., 2.], [-.55, 0., 0.], [1., 2., 2.]])
        a = ContractiveStep(make(u, source="a", destination="b"))
        b = ContractiveStep(make(-u, source="b", destination="c"))
        for engine in ENGINES:
            c = ContractiveChain([a, b], backend=engine)
            self.assertEqual((c.source_space, c.target_space), ("a", "c"))
            result = c.apply(p)
            np.testing.assert_allclose(result.points, p, atol=1.e-15, rtol=0.)
            np.testing.assert_array_equal(result.extrapolated, [False, True, True, False])
            inv = c.inverse(result.points, max_iterations=1)
            self.assertTrue(inv.converged.all())
            np.testing.assert_array_equal(inv.extrapolated, result.extrapolated)

    def test_contraction_in_mm_and_mirrored_grid(self):
        a = np.diag([-3., 1.2, 1., 1.])
        u = np.zeros((6, 5, 4, 3))
        u[..., 0] = np.arange(6)[:, None, None] * 1.23
        with self.assertRaises(ValueError):
            ContractiveStep(make(u))
        step = ContractiveStep(make(u, a))
        self.assertAlmostEqual(step.lipschitz, .41, places=12)
        self.assertGreaterEqual(step.lipschitz, .41)
        for engine in ENGINES:
            c = ContractiveChain([step], backend=engine)
            x = np.array([[-2., 3., 0.], [-12., 3., 0.], [0., 2., 2.]])
            y = c.apply(x)
            np.testing.assert_allclose(y.points[:, 0], x[:, 0]*.59, rtol=0, atol=1.e-13)
            back = c.inverse(y.points, max_iterations=1)
            np.testing.assert_array_equal(back.converged, [False, False, True])
            self.assertTrue(np.isnan(back.points[:2]).all())
            self.assertTrue(np.isnan(back.residual_mm[:2]).all())
            np.testing.assert_array_equal(back.status[:2], InverseStatus.ITERATION_LIMIT)
            np.testing.assert_allclose(c.inverse(y.points).points, x, rtol=0., atol=1.e-8)

    def test_sheared_basis_directional_bound(self):
        a = np.array([[2., .6, .1, 0.], [-.1, 1.7, .23, 2.],
                      [.07, .35, .9, 4.], [0., 0., 0., 1.]])
        grid = np.moveaxis(np.indices((3, 4, 6)), 0, -1)
        m = np.array([[.03, .1, 0.], [.13, .12, .08], [0., -.19, .016]])
        step = ContractiveStep(make(grid @ m.T, a))
        lengths = np.linalg.norm(m, axis=0)
        expected = max(np.linalg.norm(np.linalg.solve(a[:3, :3].T, lengths * signs))
                       for signs in itertools.product([-1., 1.], repeat=3))
        self.assertGreaterEqual(step.lipschitz, expected)
        self.assertAlmostEqual(step.lipschitz, expected, places=12)
        self.assertGreaterEqual(step.lipschitz, np.linalg.norm(m @ np.linalg.inv(a[:3, :3]), 2))

    def test_direction_guard(self):
        u = np.zeros((2, 2, 2, 3))
        for value in (-1.3, -1., -1.+1.e-14, 1., 2.):
            u[1, :, :, 0] = value
            with self.assertRaises(ValueError):
                ContractiveStep(make(u))
        u[1, :, :, 0] = -.9999
        step = ContractiveStep(make(u))
        self.assertLess(step.lipschitz, 1.)
        for engine in ENGINES:
            c = ContractiveChain([step], backend=engine)
            y = c.apply([[.5, .5, .5]])
            self.assertGreater(y.points[0, 0], 0.)
            self.assertFalse(c.inverse(y.points, max_iterations=5).converged[0])

    def test_backend_equivalence_and_unsupported_selection(self):
        chain = ContractiveChain(self.steps)
        self.assertEqual(chain.backend, ENGINES[-1])
        if "native" not in ENGINES:
            with self.assertRaises(RuntimeError):
                ContractiveChain(self.steps, backend="native")
            return
        a = ContractiveChain(self.steps, backend="numpy")
        f = chain.apply(self.p)
        g = a.apply(self.p)
        np.testing.assert_allclose(f.points, g.points, rtol=0, atol=1.e-14)
        np.testing.assert_array_equal(f.extrapolated, g.extrapolated)
        u = chain.inverse(self.p)
        v = a.inverse(self.p)
        np.testing.assert_array_equal(u.status, v.status)
        np.testing.assert_allclose(u.points, v.points, atol=1.e-13, rtol=0.)
        self.assertTrue(u.converged.all())

    def test_empty_and_invalid_queries(self):
        for engine in ENGINES:
            c = ContractiveChain(self.steps, backend=engine)
            p = np.empty((0, 3))
            self.assertEqual(c.apply(p).points.shape, (0, 3))
            self.assertEqual(c.inverse(p).residual_mm.shape, (0,))
            for q in ([0., 2., 1.], [[1., 3.]], [[np.nan, 0, 0]],
                      [[0., np.inf, 9]], np.zeros((1, 3), dtype=complex)):
                with self.assertRaises(ValueError):
                    c.apply(q)
            for t in (False, np.nan, -1., 0., np.inf):
                with self.assertRaises(ValueError):
                    c.inverse(p, tolerance_mm=t)
            with self.assertRaises(ValueError):
                c.inverse(p, max_iterations=True)
            with self.assertRaises(ValueError):
                c.apply(p, chunk_size=0)

    def test_invalid_layers(self):
        with self.assertRaises(ValueError):
            ContractiveChain([])
        with self.assertRaises(ValueError):
            ContractiveChain(self.steps, backend="other")
        u = np.zeros((2, 3, 4, 3))
        w = make(u, source="foo", destination="other")
        with self.assertRaises(ValueError):
            ContractiveChain([ContractiveStep(w), *self.steps])
        with self.assertRaises(ValueError):
            ContractiveStep(w, repetitions=2)
        for n in (2.2, 0, -1, True, 2**32):
            with self.assertRaises(ValueError):
                ContractiveStep(w, repetitions=n)
        with self.assertRaises(ValueError):
            ContractiveStep(make(u[:1]))
        with self.assertRaises(ValueError):
            ContractiveStep(make(u.astype(complex)))
        u[0] = np.inf
        with self.assertRaises(ValueError):
            ContractiveStep(w)


if __name__ == "__main__":
    unittest.main()
