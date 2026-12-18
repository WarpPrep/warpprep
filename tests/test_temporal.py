import unittest
import numpy as np
from warpprep.ops.temporal import TemporalDifferences


class TestTemporal(unittest.TestCase):
    def test_cross_batch(self):
        rng = np.random.default_rng(100)
        x = rng.normal(size=(19, 8, 12, 4))
        p = rng.normal(size=(19, 6))
        mask = x[0] > 0
        acc = TemporalDifferences(mask)
        points = []
        for start in range(0, 19, 7):
            for i in range(start, min(start+7, 19)):
                points.append(acc.add(i, x[i], p[i]))
        f, d = np.transpose(points)
        self.assertTrue(np.isnan(f[0]) and np.isnan(d[0]))
        expected = np.abs(np.diff(p, axis=0)*[1, 1, 1, 50, 50, 50]).sum(axis=1)
        np.testing.assert_allclose(f[1:], expected)
        np.testing.assert_allclose(d[1:], np.sqrt((np.diff(x[:, mask], axis=0)**2).mean(1)))
        with self.assertRaises(ValueError):
            acc.add(18, x[-1], p[-1])
