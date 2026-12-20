"""Procedural invariants for the optional single-scale solver."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

from warpprep import Grid
from warpprep.ops import symmetric as s


def installed(backend):
    return Path(s.__file__).with_name(f"_symmetric_{backend}.so").is_file()


def example():
    grid = Grid((19, 17, 15), np.eye(4))
    z, y, x = np.indices(grid.shape[::-1], np.float32)
    a = (13 * x + x * y + 7 * z + z * y + (x + y + z) % 5) % 29
    b = np.roll(a, 1, axis=-1)
    config = dict(
        fixed_grid=grid, moving_grid=grid, domain=grid,
        iterations=2, work_units=4, backend="cpu",
    )
    return a, b, config


class TestInterface(unittest.TestCase):
    def test_unsupported(self):
        a, b, cfg = example()
        tilted = np.eye(4)
        tilted[0, 1] = 0.1
        for key, value in (
            ("backend", "auto"), ("iterations", 0), ("iterations", True),
            ("work_units", 1.0), ("iterations", 201), ("work_units", 4097),
            ("threads", -1), ("device", 1), ("learning_rate", np.nan),
            ("linear_queue", [np.diag([-1, 1, 1, 1])]),
            ("linear_queue", [np.eye(4)] * 5), ("linear_queue", [np.eye(3)]),
            ("domain", Grid(cfg["domain"].shape, tilted)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                s.solve_level(a, b, **{**cfg, key: value})
        for invalid in (a.astype(np.float64), a[1:], a.T, a * np.nan):
            with self.assertRaises(ValueError):
                s.solve_level(invalid, b, **cfg)
        with self.assertRaises(TypeError):
            s.solve_level(a, b, stop=1, **cfg)

    def test_host_inverse(self):
        _, _, cfg = example()
        domain = cfg["domain"]
        pose = np.eye(4)
        pose[0, 1], pose[1, 0] = 0.25, -0.25
        pose[:3, 3] = [4.0, -2.0, 1.0]
        tilted = Grid(domain.shape, pose)
        inv = np.linalg.inv(pose[:3, :3])
        inv[0, 0] = np.nextafter(inv[0, 0], 0.0)
        inv.setflags(write=False)
        _, geom, _ = s._geometry(domain, domain, tilted, (), (None, None, inv))
        np.testing.assert_array_equal(geom[24:27], pose[:3, 3])
        np.testing.assert_array_equal(geom[27:36], inv.ravel())

    def test_invalid_host_inverse(self):
        a, b, cfg = example()
        for last in (np.eye(2), np.ones((3, 3)), np.eye(3, dtype=np.float32),
                     np.eye(3) * np.nan, np.diag([1., 1., -1.]), np.eye(3) * 1.0000001):
            with self.subTest(entry=last), self.assertRaises(ValueError):
                s.solve_level(a, b, **cfg, world_to_index_bases=(None, None, last))
        with self.assertRaises(ValueError):
            s.solve_level(a, b, **cfg, world_to_index_bases=(None,))

    def test_missing_backend(self):
        a, b, cfg = example()
        s._link.cache_clear()
        with mock.patch.object(s.ct, "CDLL", side_effect=OSError()):
            with self.assertRaisesRegex(RuntimeError, "optional cpu"):
                s.solve_level(a, b, **cfg)
        self.assertEqual(s._link.cache_info().currsize, 0)


class Invariants:
    def setUp(self):
        self.a, self.b, self.cfg = example()
        self.cfg["backend"] = self.kind

    def solve(self, **kwargs):
        return s.solve_level(self.a, self.b, **{**self.cfg, **kwargs})

    def test_pose_with_explicit_bases(self):
        inverse = np.eye(3)
        inverse.setflags(write=False)
        expected = self.solve()
        actual = self.solve(world_to_index_bases=(inverse, inverse, inverse))
        self.assertEqual(expected.history, actual.history)
        for a, b in zip(actual.fields.arrays(), expected.fields.arrays()):
            np.testing.assert_array_equal(a, b)

    def test_identity_and_constant_signal(self):
        for image in (self.a, np.zeros_like(self.a)):
            r = s.solve_level(image, image, **self.cfg)
            self.assertEqual([u.score for u in r.history], [-1.0, -1.0])
            self.assertEqual(r.backend, self.kind)
            self.assertEqual(r.partitions, 4)
            self.assertGreater(r.workspace_bytes, 0)
            for d in r.fields.arrays():
                self.assertEqual(d.dtype, np.float32)
                self.assertEqual(d.shape, (*self.a.shape, 3))
                np.testing.assert_array_equal(d, 0)

    def test_integer_pull_and_noncommuting_queue(self):
        # Each window is evaluated on an interior lattice. An XYZ reflection
        # of two axes and a translation do not commute.
        r = np.diag([-1.0, -1.0, 1.0, 1.0])
        r[:2, 3] = [18, 16]
        t = np.eye(4)
        t[0, 3] = 1
        self.b = np.roll(self.a[:, ::-1, ::-1], 1, axis=2).copy()
        dom = np.eye(4)
        dom[:3, 3] = [2, 1, 1]
        interior = Grid((15, 15, 13), dom)
        correct = self.solve(domain=interior, linear_queue=[t, r])
        wrong = self.solve(domain=interior, linear_queue=[r, t])
        for d in correct.fields.arrays():
            np.testing.assert_array_equal(d, 0)
        self.assertEqual(correct.history[0].score, -1.0)
        self.assertGreater(wrong.history[0].score, -0.9)
        self.assertTrue(np.any(wrong.fields.moving))

    def test_independent_grids_and_reversed_axis(self):
        self.b = np.pad(self.a[:, :, ::-1], ((0, 2), (1, 0), (0, 1)))
        rotation = np.diag([-1.0, 1.0, 1.0, 1.0])
        rotation[:3, 3] = [18, -1, 0]
        moving = Grid(self.b.shape[::-1], rotation)
        d = rotation.copy()
        d[1, 3] = 0
        fixed = self.cfg["fixed_grid"]
        result = self.solve(domain=Grid(fixed.shape, d), moving_grid=moving)
        for a in result.fields.arrays():
            np.testing.assert_array_equal(a, 0)

    def test_steps_restart_and_cancellation(self):
        calls = []
        a, b = self.a.copy(), self.b.copy()
        first = self.solve(stop=lambda u: calls.append(u) is None)
        self.assertTrue(first.stopped)
        self.assertEqual(tuple(calls), first.history)
        self.assertEqual(len(calls), 1)
        seed = first.fields
        copy = [x.copy() for x in seed.arrays()]
        with self.assertRaisesRegex(LookupError, "abort"):
            self.solve(initial=seed, stop=lambda u: self.fail_from_callback(u))
        with self.assertRaises(TypeError):
            self.solve(stop=lambda _: 3)
        end = self.solve(initial=seed, iterations=1)
        both = self.solve()
        self.assertFalse(both.stopped)
        self.assertEqual(both.history[1].score, end.history[0].score)
        self.assertTrue(all(2 <= x <= 40 for x in both.inverse_iterations))
        for old, new, expect, got in zip(copy, seed.arrays(), both.fields.arrays(), end.fields.arrays()):
            np.testing.assert_array_equal(old, new)
            self.assertFalse(np.shares_memory(new, got))
            np.testing.assert_array_equal(expect, got)
            for axis in range(3):
                np.testing.assert_array_equal(np.take(got, (0, -1), axis=axis), 0)
        np.testing.assert_array_equal(a, self.a)
        np.testing.assert_array_equal(b, self.b)
        with self.assertRaises(ValueError):
            self.solve(initial=s.HalfFields(copy[0] * np.nan, *copy[1:]))

    @staticmethod
    def fail_from_callback(_):
        raise LookupError("abort")

    def test_aliases_and_symmetry(self):
        a = np.zeros((*self.a.shape, 3), np.float32)
        seed = s.HalfFields(a, a, a, a)
        direct = self.solve(initial=seed)
        swapped = s.solve_level(self.b, self.a, **self.cfg)
        np.testing.assert_array_equal(a, 0)
        self.assertTrue(np.any(direct.fields.fixed))
        for i, x in enumerate(direct.fields.arrays()):
            np.testing.assert_array_equal(x, swapped.fields.arrays()[i ^ 1])
            self.assertFalse(np.shares_memory(x, a))
        for f, m in zip(direct.history, swapped.history):
            self.assertEqual(f.fixed_score, m.moving_score)
            self.assertEqual(f.moving_score, m.fixed_score)


@unittest.skipUnless(installed("cpu"), "No optional symmetric CPU library")
class TestCPU(Invariants, unittest.TestCase):
    kind = "cpu"

    def test_concurrent_calls(self):
        with ThreadPoolExecutor(2) as pool:
            one, two = list(pool.map(lambda n: self.solve(threads=n), (1, 2)))
        self.assertEqual(one.threads, 1)
        self.assertIn(two.threads, (1, 2))
        self.assertIsNone(one.device)
        self.assertEqual(one.history, two.history)
        for x, y in zip(one.fields.arrays(), two.fields.arrays()):
            np.testing.assert_array_equal(x, y)


@unittest.skipUnless(installed("cuda"), "No optional symmetric CUDA library")
class TestCUDA(Invariants, unittest.TestCase):
    kind = "cuda"

    def test_target(self):
        with self.assertRaises(RuntimeError):
            self.solve(device=2**30)
        r = self.solve(device=0)
        self.assertIsNone(r.threads)
        self.assertEqual(r.device, 0)

    @unittest.skipUnless(installed("cpu"), "No symmetric CPU comparator")
    def test_match_cpu(self):
        left, right = self.solve(backend="cpu"), self.solve(backend="cuda")
        self.assertEqual(left.history, right.history)
        for x, y in zip(left.fields.arrays(), right.fields.arrays()):
            np.testing.assert_array_equal(x, y)
