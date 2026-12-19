import unittest

import numpy as np
from scipy.ndimage import map_coordinates

from warpprep import Grid
from warpprep.ops.projection import probe_frames, project_series, projection_matrix


def sample(frames, xyz):
    return np.stack([map_coordinates(f, xyz[:, ::-1].T, order=1) for f in frames], axis=1)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.grid = Grid((8, 5, 4), np.diag([-2., 3., 4., 1.]))
        self.points = np.array([[1.2, 3.67, 2.54], [0, 0, 0], [7, 4, 3], [5.5, 2., 0.08]])
        self.frames = np.random.default_rng(13).normal(size=(9, 4, 5, 8))
        self.probes = probe_frames(self.grid)
        self.a = sample(self.probes, self.points)

    def test_multiple_depths_repeats_and_time_order(self):
        xyz = [self.points, self.points * 0.61, self.points]
        m = projection_matrix(self.grid, (sample(self.probes, p) for p in xyz))
        expected = np.mean([sample(self.frames, p) for p in xyz], axis=0).T
        self.assertTrue(m.has_canonical_format)
        result = project_series(self.grid, m, self.frames)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result, expected, atol=3e-7, rtol=1e-6)
        np.testing.assert_array_equal(project_series(self.grid, m, self.frames[::-1]), result[::-1])

    def test_missing_support_or_geometry(self):
        for samples in ([], [self.a, self.a[:2]], [self.a[:, :11]], [self.a.astype(int)]):
            with self.assertRaises(ValueError):
                projection_matrix(self.grid, samples)
        for col, value in ((0, .4), (1, -9), (1, 0), (5, -.1), (4, 1), (6, np.nan)):
            a = self.a.copy()
            a[0, col] = value
            with self.assertRaises(ValueError):
                projection_matrix(self.grid, [a])
        with self.assertRaises(ValueError):
            probe_frames(Grid((4, 3, 1), np.eye(4)))

    def test_nonseparable_and_ambiguous(self):
        a = sample(self.probes, np.array([[2.5, 2.5, 1.5]]))
        a[0, 4:8] += [.1, -.1, -.1, .1]  # Preserve mass and all three moments.
        with self.assertRaisesRegex(ValueError, "Non-trilinear"):
            projection_matrix(self.grid, [a])
        a = sample(self.probes, np.array([[2 + 1e-7, 2., 1.]]))
        a[0, 1] = -2
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            projection_matrix(self.grid, [a[:, :12]])
        m = projection_matrix(self.grid, [a])
        self.assertGreater(m.data.min(), 0)
        self.assertEqual(m.nnz, 2)

    def test_signed_roundoff_on_both_sides(self):
        points = np.array([[2 - 1e-7, 2., 1.], [2 + 1e-7, 2., 1.]])
        a = sample(self.probes, points)
        a[:, 1] = -2
        matrix = projection_matrix(self.grid, [a])
        zyx = np.zeros((1, 4, 5, 8), dtype=np.float32)
        zyx[0, 1, 2, [1, 3]] = [-1, 1]
        actual = project_series(self.grid, matrix, zyx)
        np.testing.assert_allclose(actual, [[-1e-7, 1e-7]], atol=1e-12)
        a[:, 13] = 0
        with self.assertRaises(ValueError):
            projection_matrix(self.grid, [a])

    def test_compact_channels_and_signature_integrity(self):
        compact = probe_frames(self.grid, signed_neighbors=False)
        np.testing.assert_array_equal(compact, self.probes[:12])
        csr = projection_matrix(self.grid, [self.a])
        other = projection_matrix(self.grid, [self.a[:, :12]])
        np.testing.assert_equal(csr.toarray(), other.toarray())
        with self.assertRaises(ValueError):
            projection_matrix(self.grid, [self.a, self.a[:, :12]])
        invalid = self.a.copy()
        invalid[:, 12] += 0.5
        with self.assertRaises(ValueError):
            projection_matrix(self.grid, [invalid])

    def test_reject_invalid_series_and_corrupt_coefficients(self):
        m = projection_matrix(self.grid, [self.a])
        for x in (self.frames[0], self.frames[:0], self.frames.T, self.frames * np.nan):
            with self.assertRaises(ValueError):
                project_series(self.grid, m, x)
        for invalid in (np.nan, -1, 1.5):
            damaged = m.copy()
            damaged.data[0] = invalid
            with self.assertRaises(ValueError):
                project_series(self.grid, damaged, self.frames)
        damaged = m.copy()
        damaged.indices[2] = m.shape[1]
        with self.assertRaises(ValueError):
            project_series(self.grid, damaged, self.frames)
