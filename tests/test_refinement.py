import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from warpprep import Grid

if find_spec("torch"):
    import torch
    from warpprep.core.refinement import _search, refine_velocity
    from warpprep.core.tensor_cc import tensor_local_cc
    from warpprep.core.velocity import Pull, exponentiate


@unittest.skipUnless(find_spec("torch"), "optional torch tests")
class TestRefinement(unittest.TestCase):
    def setUp(self):
        self.grid = Grid((12, 14, 16), np.diag([1.25, 1.25, 1.25, 1.]))
        self.identity = np.eye(4)
        x, y, z = np.indices(self.grid.shape)
        data = np.exp(-((x-5.)**2 + (y-6.)**2 + (z-8.)**2) / 13.)
        self.fixed = torch.from_numpy(.8 * data)
        self.moving = self.fixed.roll(1, 0)

    def run_case(self, **options):
        return refine_velocity(self.fixed, self.moving, self.grid, self.grid,
                               self.identity, max_step_mm=.25, iterations=3, **options)

    def test_one_forward_per_new_state(self):
        visits, gradients = [], []

        def evaluate(x):
            visits.append(float(x))
            return 2. - (float(x) - 1.)**2, x

        def propose(x, state):
            self.assertEqual(float(x), float(state))
            gradients.append(float(x))
            return x + 2.

        out = _search(torch.tensor(0.), 5, evaluate, propose)
        self.assertEqual(visits, [0., 2., 1., 3., 2., 1.5, 1.25])
        self.assertEqual(gradients, [0., 1.])
        self.assertEqual([s.fraction for s in out.trace], [.5, 0.])
        self.assertEqual(out.evaluations, len(visits))
        self.assertEqual(out.score, 2.)
        self.assertEqual(float(out.velocity), 1.)

    def test_final_small_improvement_committed(self):
        out = _search(torch.tensor(0., dtype=torch.float64), 10,
                      lambda x: (float(x) + 1., x), lambda x, _: x + 1e-7)
        self.assertEqual(len(out.trace), 1)
        self.assertEqual(out.score, out.trace[-1].trials[-1])
        self.assertGreater(out.score, 1.)

    def test_explicit_objective_and_no_input_grad(self):
        initial = torch.zeros(self.grid.shape + (3,), dtype=torch.float64, requires_grad=True)
        self.fixed.requires_grad_(True)
        with patch("warpprep.core.refinement.tensor_local_cc", wraps=tensor_local_cc) as metric:
            with torch.no_grad():
                out = self.run_case(initial=initial)
        self.assertEqual(metric.call_count, out.evaluations)
        self.assertFalse(out.velocity.requires_grad)
        self.assertIsNone(initial.grad)
        self.assertIsNone(self.fixed.grad)
        self.assertEqual(initial.detach().abs().max().item(), 0.)
        self.assertGreater(out.score, out.trace[0].initial)
        pull = Pull(self.grid, self.grid, self.identity)
        a, b = (pull(im.detach(), exponentiate(out.velocity, self.grid, time=t))
                for im, t in [(self.fixed, -.5), (self.moving, .5)])
        self.assertAlmostEqual(out.score, tensor_local_cc(a, b).scores.sum().item())
        self.assertGreater(out.velocity[5:7, 6:8, 7:9, 0].mean().item(), 0.)

    def test_two_grids_and_physical_affine(self):
        shift = np.eye(4)
        shift[:3, 3] = (3., 2., -1.)
        second = Grid((13, 14, 16), shift @ self.grid.affine)
        moved = torch.cat([self.moving, self.moving[0:1] * 0.])
        out = refine_velocity(self.fixed, moved, self.grid, second, shift,
                              max_step_mm=.25, iterations=2)
        self.assertEqual(out.velocity.shape, self.grid.shape + (3,))
        self.assertGreater(out.score, out.trace[0].initial)

    def test_bad_input(self):
        for bad in [torch.ones((1,)), torch.full(self.grid.shape + (3,), float("nan"),
                                                 dtype=torch.float64)]:
            with self.assertRaises(ValueError):
                self.run_case(initial=bad)
        for size, steps in [(0., 1), (-1., 1), (float("inf"), 2), (.25, False), (.25, 0)]:
            with self.assertRaises(ValueError):
                refine_velocity(self.fixed, self.moving, self.grid, self.grid,
                                self.identity, max_step_mm=size, iterations=steps)
        self.fixed[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            self.run_case()
        self.fixed.zero_()
        with self.assertRaisesRegex(ValueError, "objective"):
            self.run_case()
        self.fixed = self.fixed.float()
        with self.assertRaisesRegex(ValueError, "double"):
            self.run_case()
