import unittest

import numpy as np

from warpprep.core.local_cc import local_squared_correlation


def oracle(x, y, radius):
    """Accumulate individual window derivatives directly in image space."""
    scores, gx, gy = (np.zeros(x.shape) for _ in range(3))
    active = np.zeros(x.shape, bool)
    for center in np.ndindex(x.shape):
        loc = tuple(slice(max(0, k - radius), k + radius + 1) for k in center)
        dx, dy = x[loc] - x[loc].mean(), y[loc] - y[loc].mean()
        aa, bb, ab = (dx * dx).sum(), (dy * dy).sum(), (dx * dy).sum()
        if min(aa, bb) <= 1e-10 * dx.size:
            continue
        scores[center] = ab**2 / (aa * bb)
        active[center] = True
        gx[loc] += (2 * ab / aa / bb) * (dy - dx * (ab / aa))
        gy[loc] += (2 * ab / aa / bb) * (dx - dy * (ab / bb))
    return scores, gx, gy, active


class TestLocalCorrelation(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(112)
        self.x, self.y = self.rng.uniform(-.6, .6, size=(2, 7, 6, 5))

    def test_direct_and_clipped(self):
        for shape, radius in [((7, 6, 5), 2), ((6, 4, 1), 1), ((3, 2, 1), 5)]:
            x, y = self.rng.uniform(-.7, .7, size=(2,) + shape)
            res = local_squared_correlation(x, y, radius=radius)
            s, u, v, mask = oracle(x, y, radius)
            np.testing.assert_array_equal(res.active, mask)
            for a, b in [(s, res.scores), (u, res.fixed_gradient), (v, res.moving_gradient)]:
                np.testing.assert_allclose(a, b, atol=2e-12, rtol=1e-10)

    def test_directional_derivatives(self):
        for dx, dy in [(self.x * 0, self.x), (self.y, self.y * 0)]:
            z = local_squared_correlation(self.x, self.y, radius=1)
            analytic = (z.fixed_gradient * dx + z.moving_gradient * dy).sum()
            eps = 1e-5
            def value(h):
                w = local_squared_correlation(self.x + h * dx, self.y + h * dy, radius=1)
                np.testing.assert_array_equal(w.active, z.active)
                return w.scores.sum()
            self.assertAlmostEqual(analytic, (value(eps) - value(-eps)) / (2 * eps), places=6)

    def test_two_halos_and_symmetry(self):
        x = np.zeros((18, 19, 20))
        x[7:9, 8:11, 0:3] = .5
        y = self.rng.uniform(-.9, .9, size=x.shape)
        a = local_squared_correlation(x, y, radius=2, bounded=True)
        b = local_squared_correlation(y, x, radius=2)
        self.assertEqual(a.evaluated_shape, (10, 11, 7))
        np.testing.assert_array_equal(a.active, b.active)
        np.testing.assert_allclose(a.scores, b.scores, atol=1e-12)
        np.testing.assert_allclose(a.moving_gradient, b.fixed_gradient, atol=1e-12)
        np.testing.assert_allclose(a.fixed_gradient, b.moving_gradient, atol=1e-12)
        self.assertTrue(np.any(a.moving_gradient[3]))
        self.assertFalse(np.any(a.moving_gradient[:3]))

    def test_nearly_constant_signal(self):
        x = .75 + self.x * 5e-5
        z = local_squared_correlation(x, self.y, radius=1, bounded=True)
        s, u, v, mask = oracle(x, self.y, 1)
        self.assertGreater(z.recentered, 0)
        np.testing.assert_array_equal(z.active, mask)
        np.testing.assert_allclose(z.scores, s, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(z.fixed_gradient, u, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(z.moving_gradient, v, rtol=1e-5, atol=1e-6)

    def test_empty_and_constant(self):
        for x in (np.zeros_like(self.x), np.ones_like(self.x)):
            r = local_squared_correlation(x, self.y, bounded=True)
            for v in (r.active, r.scores, r.fixed_gradient, r.moving_gradient):
                self.assertEqual(v.shape, x.shape)
                self.assertFalse(np.any(v))

    def test_bad_inputs(self):
        for y in (self.x[:-1], self.x * np.nan, self.x * 100, 1j * self.x):
            with self.assertRaises(ValueError):
                local_squared_correlation(self.x, y)
        for r in (0, -1, 1.75, True):
            with self.assertRaises((TypeError, ValueError)):
                local_squared_correlation(self.x, self.y, radius=r)
