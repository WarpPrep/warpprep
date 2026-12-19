import itertools
import unittest
from unittest.mock import patch

import numpy as np

from warpprep.core.geometry import Grid
from warpprep.ops.probes import probe_locations
from warpprep.ops.resample import PullSeries


class TestProbes(unittest.TestCase):
    def setUp(self):
        self.shape = (5, 6, 7)
        self.c = np.indices(self.shape, dtype=np.float64)
        self.c[0] -= 0.25
        self.c[1] += 0.375
        self.poses = np.repeat(np.eye(4)[None], 3, axis=0)
        self.poses[1, :3, 3] = [0.125, -0.25, 1.0]
        self.poses[2, :2, :2] = [[0, -1], [1, 0]]
        self.hz = np.arange(np.prod(self.shape), dtype=np.float32).reshape(self.shape) - 88
        self.grid = Grid((11, 9, 13), np.array([
            [0., -1.5, 0., 40.], [.8, 0., 0., -12.], [0., 0., -2., 33.], [0., 0., 0., 1.],
        ]))
        self.sites = np.array([[0, 0, 0], [4, 1, 5], [3, 5, 6], [4, 1, 5]])

    def test_explicit_point_order_and_units(self):
        for axis, sign, bits in itertools.product(range(3), (-1, 1), itertools.product((0, 1), repeat=3)):
            flips = tuple(i for i, b in enumerate(bits) if b)
            plan = PullSeries(self.c, self.poses, self.hz, axis, sign / 32, True)
            observed = list(probe_locations(plan, self.grid, flips, self.sites, [2, 0, 2, 1]))
            self.assertEqual([r[0] for r in observed], [2, 0, 2, 1])
            for frame, actual in observed:
                expected = []
                for site in self.sites:
                    x = self.c[(slice(None), *site)]
                    p = self.poses[frame] @ np.r_[x, 1.]
                    p[axis] += float(self.hz[tuple(site)]) * sign / 32
                    for index in flips:
                        p[index] = self.grid.shape[index] - 1 - p[index]
                    expected.append((self.grid.affine @ p)[:3])
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
            self.assertFalse(np.shares_memory(observed[0][1], observed[2][1]))

    def test_identical_to_full_cpu_coordinates(self):
        plan = PullSeries(self.c, self.poses, self.hz, 2, .045)
        def capture(frame, points, **kwargs):
            self.recorded = points.copy()
            return np.zeros(self.shape, dtype=np.float32)
        with patch("warpprep.ops.resample.map_coordinates", side_effect=capture):
            plan.cpu_lane()(1, self.hz)
        grid = Grid(self.shape, np.eye(4))
        _, actual = next(probe_locations(plan, grid, (), self.sites, [1]))
        np.testing.assert_array_equal(actual, self.recorded[(slice(None), *self.sites.T)].T)

    def test_no_clamping_and_no_field(self):
        grid = Grid(self.shape, np.eye(4))
        plan = PullSeries(self.c, self.poses, np.zeros_like(self.hz))
        _, actual = next(probe_locations(plan, grid, (), self.sites[:1], [0]))
        np.testing.assert_array_equal(actual, [[-0.25, 0.375, 0]])

    def test_bad_requests(self):
        plan = PullSeries(self.c, self.poses, self.hz)
        for bad in ([-1], [3], [0.0], [True], [], [[0]], [2**63]):
            with self.assertRaises(ValueError):
                list(probe_locations(plan, self.grid, (), self.sites, bad))
        for sites in ([[-1, 1, 2]], [[0, 6, 1]], [[1., 2., 1.]], [1, 2, 3], [], [[0, 1]]):
            with self.assertRaises(ValueError):
                list(probe_locations(plan, self.grid, (), sites, [0]))
        for flips in ((-1,), (2, 2), (False,), (0.,), (3,)):
            with self.assertRaises(ValueError):
                list(probe_locations(plan, self.grid, flips, self.sites, [0]))
