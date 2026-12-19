import unittest
from importlib.util import find_spec

import numpy as np

from warpprep import Grid
from warpprep.core.local_cc import local_squared_correlation

if find_spec("torch"):
    import torch
    from warpprep.core.tensor_cc import tensor_local_cc
    from warpprep.core.velocity import Pull, exponentiate


@unittest.skipUnless(find_spec("torch"), "optional torch tests")
class TestTensorCC(unittest.TestCase):
    def compare(self, a, b, radius=2):
        ref = local_squared_correlation(a, b, radius=radius)
        for bounded in (False, True):
            result = tensor_local_cc(torch.tensor(a), torch.tensor(b), radius=radius,
                                     bounded=bounded)
            np.testing.assert_array_equal(result.active.numpy(), ref.active)
            self.assertEqual(result.recentered, ref.recentered)
            for k in ("scores", "fixed_gradient", "moving_gradient"):
                np.testing.assert_allclose(getattr(result, k).numpy(), getattr(ref, k),
                                           atol=1e-8, rtol=1e-8)
        return result

    def test_range(self):
        rng = np.random.default_rng(891)
        a = np.zeros((22, 24, 26))
        b = rng.uniform(-1., 1., size=a.shape)
        self.assertEqual(self.compare(a, b).evaluated_shape, (0, 0, 0))
        a[0:2, 10:18, 18:23] = .4
        self.assertEqual(self.compare(a, b).evaluated_shape, (6, 16, 12))
        a[-1, -1, -1] = -.8
        self.assertEqual(self.compare(a, b).evaluated_shape, (22, 18, 12))
        self.compare(a[:3, :1], b[:3, :1], radius=7)
        self.compare(b[:3, :1], b[:3, :1]**2, radius=7)

    def test_noncontiguous_support(self):
        from warpprep.core.tensor_cc import _range

        signal = torch.zeros(9, 13, 17)
        signal[2:4, 7:9, 1:2] = -1.
        box = _range(signal.permute(2, 0, 1), 1)
        self.assertEqual(box, (slice(0, 4), slice(0, 6), slice(5, 11)))

    def test_low_variance(self):
        rng = np.random.default_rng(436)
        a = rng.uniform(-1., 1., size=(14, 15, 10))
        b = .8 + rng.normal(scale=2e-5, size=a.shape)
        result = self.compare(a, b)
        self.assertGreater(result.recentered, 0)

    def test_symmetric_loss(self):
        rng = np.random.default_rng(561)
        g = Grid((11, 12, 13), [[0., -2., 0., 6.], [0., .2, 1.8, -9.],
                                [1.3, 0., 0., -4.5], [0., 0., 0., 1.]])
        plan = Pull(g, g, np.eye(4))
        v = torch.tensor(rng.normal(scale=.2, size=g.shape + (3,)), requires_grad=True)
        d = torch.tensor(rng.normal(size=v.shape))
        x = torch.tensor(rng.uniform(-.9, .9, size=g.shape))
        y = torch.tensor(rng.uniform(-.9, .9, size=g.shape))

        def pair(w):
            a = plan(x, exponentiate(w, g, time=-.5, steps=3))
            b = plan(y, exponentiate(w, g, time=.5, steps=3))
            return a, b

        def objective(w):
            a, b = pair(w)
            return local_squared_correlation(a.detach().numpy(), b.detach().numpy(),
                                             radius=2).scores.sum()

        a, b = pair(v)
        metric = tensor_local_cc(a, b)
        grad, = torch.autograd.grad((a, b), v, (metric.fixed_gradient, metric.moving_gradient))
        analytic = (grad * d).sum().item()
        h = 1e-7
        fd = (objective(v + h*d) - objective(v - h*d)) / (2*h)
        self.assertLess(abs(fd-analytic), 1e-5*max(1., abs(fd)))
        self.assertGreater(abs(fd+analytic), .001)

    def test_invalid(self):
        x = torch.zeros((2, 3, 4))
        for other in (x+3, x+float("nan"), x[..., :1], x.long()):
            with self.assertRaises(ValueError):
                tensor_local_cc(x, other)
