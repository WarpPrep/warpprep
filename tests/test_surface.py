import unittest

import numpy as np

from warpprep.core.surface import Hemisphere, check_mesh, nearest_sphere, sample_frame


class TestSurface(unittest.TestCase):
    def test_topology(self):
        v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        s = Hemisphere(v, v*2, f, np.ones(4, bool))
        self.assertAlmostEqual(s.validate()["white"]["volume"], 1./6)
        np.testing.assert_array_equal(s.midpoints(np.eye(4)), v*1.5)
        for bad in [f[::-1, ::-1], f[:-1], np.vstack([f, f]), f+1]:
            with self.assertRaises(ValueError):
                check_mesh(v, bad)
        with self.assertRaises(ValueError):
            Hemisphere(v*2, v, f, np.ones(4, bool)).validate()

    def test_lookup(self):
        points = np.eye(3)
        indices, angle = nearest_sphere(points, points[::-1]*100)
        np.testing.assert_array_equal(indices, [2, 1, 0])
        np.testing.assert_allclose(angle, 0)
        values, keep = sample_frame(np.indices((4, 5, 6))[1], np.eye(4),
                                    [[0., 2.5, 3.], [1., 4., 3.], [1., 4.1, 3.]])
        np.testing.assert_array_equal(keep, [True, True, False])
        np.testing.assert_allclose(values, [2.5, 4., np.nan])

    def test_bad_geometry(self):
        v = np.eye(3)
        s = Hemisphere(v, v * 2, np.array([[0, 1, 2]]), np.zeros(3, bool))
        with self.assertRaises(ValueError):
            s.validate()
        with self.assertRaises(ValueError):
            s.midpoints(np.zeros((4, 4)))
        with self.assertRaises(ValueError):
            nearest_sphere(np.zeros((3, 3)), v)
        with self.assertRaises(ValueError):
            sample_frame(np.full((2, 2, 2), np.nan), np.eye(4), [[0., 1., 1.]])
