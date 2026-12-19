import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse.linalg import splu

from warpprep.core.planar import _energy, relax_chart


class TestPlanar(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.], [0., 0.]])
        self.v = np.column_stack((self.xy, np.zeros(5)))
        self.f = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])

    def test_identity(self):
        for f in (self.f, self.f[:, ::-1]):
            result = relax_chart(self.v, f, self.xy)
            np.testing.assert_allclose(result.xy, self.xy)
            np.testing.assert_allclose(result.area_ratio, 1.)
            np.testing.assert_allclose(result.stretch_ratio, 1., atol=1.e-7)
            self.assertEqual(result.step_sizes, ())

    def test_descent_and_reuse(self):
        x = self.xy.copy()
        x[-1] = [.45, -.2]
        with patch("warpprep.core.planar.splu", wraps=splu) as factor:
            result = relax_chart(self.v, self.f, x)
            factor.assert_called_once()
        self.assertGreater(len(result.step_sizes), 1)
        self.assertEqual(len(result.energy), len(result.step_sizes)+1)
        self.assertTrue(np.all(np.diff(result.energy) <= 0))
        self.assertTrue(np.all(result.area_ratio > 0))
        self.assertLess(np.linalg.norm(result.xy[-1]), .1)
        np.testing.assert_array_equal(result.xy[:-1], self.xy[:-1])
        np.testing.assert_array_equal(x[-1], [.45, -.2])
        mirror = relax_chart(self.v*2, self.f, x[:, ::-1])
        np.testing.assert_allclose(mirror.xy[:, ::-1], result.xy, atol=1.e-7)

    def test_single_triangle(self):
        result = relax_chart(self.v[:3], np.array([[0, 1, 2]]), self.xy[:3])
        np.testing.assert_array_equal(result.xy, self.xy[:3])

    def test_gradient(self):
        j = np.array([[[.8, .2], [.1, 1.4]], [[1.2, .1], [.2, .9]]])
        a = np.array([2., .9])
        for s in (1., -1.):
            m = j.copy()
            m[:, 1] *= s
            _, grad = _energy(m, a, s, 1., True)
            for index in np.ndindex(m.shape):
                delta = np.zeros_like(m)
                delta[index] = 1.e-6
                p = _energy(m+delta, a, s, 1., False)
                q = _energy(m-delta, a, s, 1., False)
                self.assertAlmostEqual((p-q)/2.e-6, a[index[0]]*grad[index], places=6)

    def test_bad_input(self):
        for value in (-1, True, 1.2):
            with self.assertRaises(ValueError):
                relax_chart(self.v, self.f, self.xy, iterations=value)
        for f in (self.f+1, self.f.astype(float), np.vstack((self.f, self.f[0])),
                  np.vstack((self.f[:1, ::-1], self.f[1:])), self.f[:1]):
            with self.assertRaises(ValueError):
                relax_chart(self.v, f, self.xy)
        for value in ([1., .1], [.1, np.nan], [1.2, 0.]):
            x = self.xy.copy()
            x[-1] = value
            with self.assertRaises(ValueError):
                relax_chart(self.v, self.f, x)
        v = self.v.copy()
        v[4] = v[0]
        with self.assertRaises(ValueError):
            relax_chart(v, self.f, self.xy)

    def test_concave_or_folded(self):
        x = self.xy.copy()
        x[2] = [-.5, -.5]
        with self.assertRaises(ValueError):
            relax_chart(self.v, self.f, x)
        x[2] = [.6, .6]
        x[-1] = [.9, .9]
        with self.assertRaises(ValueError):
            relax_chart(self.v, self.f, x)
