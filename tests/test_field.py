import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from warpprep.ops import field
from warpprep.ops.field import evaluate_field

native = unittest.skipUnless(
    Path(field.__file__).with_name("_field.so").is_file(), "optional field backend"
)


def example(seed, size, n):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=size).astype("f4")
    weights = []
    for m, k in zip(n, size):
        v = rng.normal(size=(m, k)).astype("f4")
        v[rng.random(size=v.shape) < .4] = 0
        v[0, :] = 0
        weights.append(sparse.csr_matrix(v))
    return data, weights


def reference(levels):
    matrices = []
    for _, (a, b, c) in levels:
        xy = sparse.kron(a, b, format="csr")
        matrices.append(sparse.kron(xy, c, format="csr"))
    full = sparse.hstack(matrices, format="csr")
    vector = np.concatenate([vol.ravel() for vol, _ in levels])
    return (full @ vector).reshape(*(a.shape[0] for a in levels[0][1]))


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.a = example(34, (9, 8, 5), (12, 7, 10))
        self.b = example(70, (3, 4, 2), (12, 7, 10))

    @native
    def test_combined_level_order(self):
        for bundle in [(self.a,), (self.a, self.b), (self.b, self.a)]:
            result = evaluate_field(iter(bundle))
            self.assertEqual(result.dtype, np.dtype("float32"))
            self.assertEqual(result.tobytes(), reference(bundle).tobytes())

    @native
    def test_cancellation(self):
        one = [sparse.csr_matrix([[1]], dtype="f4")] * 3
        big, small, minus = [(np.full((1, 1, 1), x, dtype="f4"), one)
                             for x in [1e8, 1, -1e8]]
        self.assertEqual(evaluate_field([big, small, minus]).item(), 0)
        self.assertEqual(evaluate_field([big, minus, small]).item(), 1)

    def test_invalid_data_and_grids(self):
        v, w = self.a
        broken = [(v.astype("f8"), w), (v, w[:-1]), (v[1:], w),
                  (v[:, :, 0], w), (np.full_like(v, np.inf), w),
                  (v, [w[0].tocsc(), w[1], w[2]])]
        for bad in broken:
            with self.assertRaises(ValueError):
                evaluate_field([bad])
        with self.assertRaises(ValueError):
            evaluate_field([])

    @native
    def test_incompatible_levels(self):
        other = example(2, (5, 4, 9), (5, 7, 10))
        with self.assertRaises(ValueError):
            evaluate_field([self.a, other])

    def test_malformed_sparse_arrays(self):
        for attr, ix, val in [("indices", 1, -1), ("indptr", 0, 2),
                              ("indices", 0, 1000), ("data", 0, np.nan)]:
            v, w = example(34, (9, 8, 5), (12, 7, 10))
            getattr(w[0], attr)[ix] = val
            with self.assertRaises(ValueError):
                evaluate_field([(v, w)])
        v, w = self.a
        self.assertTrue(w[0].has_canonical_format)
        w[0].indices[1] = w[0].indices[0]
        with self.assertRaises(ValueError):
            evaluate_field([(v, w)])
