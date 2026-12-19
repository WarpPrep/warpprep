import unittest
from importlib.util import find_spec

import nibabel as nb
import numpy as np
from scipy.ndimage import map_coordinates

from warpprep import Grid

if find_spec("torch"):
    import torch
    from warpprep.core.velocity import Pull, exponentiate


def points(grid):
    return nb.affines.apply_affine(grid.affine, np.moveaxis(np.indices(grid.shape), 0, -1))


def sample(image, grid, xyz):
    indices = nb.affines.apply_affine(np.linalg.inv(grid.affine), xyz)
    return map_coordinates(image, np.moveaxis(indices, -1, 0), order=1, mode="grid-constant")


@unittest.skipUnless(find_spec("torch"), "optional torch tests")
class TestVelocity(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(67298)
        self.g = Grid((9, 10, 11), [[0., -1.5, 0., 6.], [0., .2, 1.8, -9.],
                                    [1.3, 0., 0., -4.5], [0., 0., 0., 1.]])
        self.source = Grid((12, 13, 10), [[1.7, .2, 0., -10.], [0., 1.6, .3, -11.],
                                         [0., 0., 1.4, -6.], [0., 0., 0., 1.]])
        self.a = np.array([[1., .25, 0., -3.], [-.08, 1., 0., .3],
                           [.2, 0., .97, .9], [0., 0., 0., 1.]])
        self.v = self.rng.normal(size=self.g.shape + (3,)) * .25

    def test_physical_pull(self):
        plan = Pull(self.source, self.g, self.a)
        image = self.rng.normal(size=self.source.shape)
        x = points(self.g)
        shift = torch.from_numpy(self.v)
        y = nb.affines.apply_affine(self.a, x + self.v)
        reference = sample(image, self.source, y)
        actual = plan(torch.from_numpy(image), shift).numpy()
        np.testing.assert_allclose(actual, reference, atol=1e-11, rtol=0)
        self.assertGreater(plan.support(shift).float().mean().item(), .5)
        self.assertFalse(plan.support(shift).all().item())
        for wrong in (nb.affines.apply_affine(self.a, x) + self.v, y - 2 * self.v):
            error = actual - sample(image, self.source, wrong)
            self.assertGreater(np.max(abs(error)), .1)

    def test_composition(self):
        x = points(self.g)
        for t in (-1., -.5, 0., .5, 1.):
            u = self.v * (t / 16.)
            for _ in range(4):
                u = u + np.stack([sample(c, self.g, x + u) for c in np.moveaxis(u, -1, 0)], -1)
            actual = exponentiate(torch.from_numpy(self.v), self.g, time=t, steps=4)
            np.testing.assert_allclose(actual.numpy(), u, atol=1e-11, rtol=0)

    def test_padding(self):
        grid = Grid((5, 5, 5), np.eye(4))
        data = torch.ones(grid.shape, dtype=torch.float64)
        plan = Pull(grid, grid, np.eye(4))
        d = data.new_zeros(grid.shape + (3,))
        d[:, 0, 0, 0] = data.new_tensor([-.5, -1.75, 2.25, 1.5, .75])
        actual = plan(data, d, padding="half_voxel")
        torch.testing.assert_close(actual[:, 0, 0], data.new_tensor([1., 0., 1., 0., 0.]))
        other = plan(data, d)
        torch.testing.assert_close(other[:, 0, 0], data.new_tensor([.5, .25, .75, .5, .25]))
        with self.assertRaises(ValueError):
            plan(data, d, padding="wrap")

    def test_inverse(self):
        # A constant velocity has an analytic exponential away from padding.
        v = torch.full((*self.g.shape, 3), .05, dtype=torch.double)
        f = exponentiate(v, self.g, steps=3)
        b = exponentiate(v, self.g, steps=3, time=-1.)
        round_trip = f + Pull(self.g, self.g, np.eye(4))(b, f)
        self.assertLess(round_trip[4:-4, 4:-4, 4:-4].abs().max().item(), 1e-11)

    def test_derivative(self):
        plan = Pull(self.source, self.g, self.a)
        image = torch.tensor(self.rng.normal(size=self.source.shape))
        dual = torch.tensor(self.rng.normal(size=self.g.shape))
        v = torch.tensor(self.v, requires_grad=True)

        def objective(t):
            return (plan(image, exponentiate(t, self.g, time=-.5, steps=3)) * dual).sum()

        grad, = torch.autograd.grad(objective(v), v)
        direction = torch.tensor(self.rng.normal(size=v.shape))
        h = 1e-7
        fd = (objective(v + h * direction) - objective(v - h * direction)) / (2 * h)
        analytic = (grad * direction).sum()
        torch.testing.assert_close(fd, analytic, atol=1e-5, rtol=1e-5)
        self.assertGreater(abs(fd.item() + analytic.item()), 1e-3)

    def test_contract(self):
        v = torch.tensor(self.v)
        plan = Pull(self.g, self.g, np.eye(4))
        with self.assertRaises(ValueError):
            exponentiate(v, self.g, steps=-1)
        with self.assertRaises(ValueError):
            exponentiate(v, self.source)
        with self.assertRaises(ValueError):
            plan(v.float())
        with self.assertRaises(ValueError):
            Pull(self.source, self.g, np.zeros((4, 4)))
        with self.assertRaises(TypeError):
            exponentiate(v.long(), self.g)
