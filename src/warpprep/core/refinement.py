"""Single resolution, symmetric stationary velocity refinement for research."""

from dataclasses import dataclass
from math import isfinite
from operator import index

import numpy as np
import torch
from torch.nn.functional import pad

from .geometry import Grid
from .tensor_cc import tensor_local_cc
from .velocity import Pull, exponentiate


@dataclass(frozen=True)
class SearchStep:
    """A score before updating, tested scores in order, and accepted fraction."""

    initial: float
    trials: tuple[float, ...]
    fraction: float


@dataclass(frozen=True)
class Refinement:
    """Velocity on the fixed grid in RAS mm, without the affine component."""

    velocity: torch.Tensor
    score: float
    trace: tuple[SearchStep, ...]

    @property
    def evaluations(self):
        return 1 + sum(len(s.trials) for s in self.trace)


def _filter(field, sigma, radius):
    """Separable Gaussian with zero extension, per spatial axis in voxels."""
    weights = np.exp(-np.arange(-radius, radius + 1)**2 / (2 * sigma**2))
    weights /= weights.sum()
    for axis in range(3):
        tmp = pad(field, (0, 0) * (3 - axis) + (radius, radius))
        y = field * weights[radius]
        for k in range(radius):
            for i in (k, 2 * radius - k):
                y.add_(tmp.narrow(axis, i, field.shape[axis]), alpha=float(weights[k]))
        field = y
    return field


def _window(image):
    result = 1.
    for axis, n in enumerate(image.shape):
        u = torch.arange(n, device=image.device, dtype=image.dtype)
        u = (torch.minimum(u, n - 1 - u) / 3.).clamp(0., 1.)
        shape = [1, 1, 1]
        shape[axis] = n
        result = result * (.5 - .5 * torch.cos(np.pi * u)).reshape(shape)
    return result[..., None]


def _search(velocity, steps, evaluate, propose):
    """Keep the accepted forward pass only until its derivative is used."""
    score, state = evaluate(velocity)
    history = []
    for _ in range(steps):
        candidate = propose(velocity, state)
        del state
        trials = []
        fraction = 0.
        for k in range(4):
            step = .5**k
            trial = velocity + (candidate - velocity) * step
            value, state = evaluate(trial)
            trials.append(value)
            if value > score:
                velocity = trial.detach()
                fraction = step
                break
            del state
        history.append(SearchStep(score, tuple(trials), fraction))
        if not fraction:
            break
        improvement = value - score
        previous, score = score, value
        if improvement < 1e-5 * max(1., previous):
            break
    return Refinement(velocity, score, tuple(history))


@torch.enable_grad()
def refine_velocity(fixed, moving, fixed_grid: Grid, moving_grid: Grid, affine, *,
                    max_step_mm: float, iterations: int, initial=None):
    """Refine a stationary velocity on one resolution of a prepared image pair.

    The fixed and moving images are 3D float64 tensors in XYZ order. Both
    images must have finite values of magnitude at most one. Supply their
    own physical grids and an affine from fixed to moving RAS millimeters.
    Optional initial velocity has fixed-grid shape followed by 3 components
    in RAS mm. Prepare any pyramid, antialiasing and intensity scaling outside
    this function. Spatial smoothing uses voxel units. Use isotropic fixed
    grids for isotropic regularization.

    The objective sums squared local correlations at the halfway point.
    Backtracking accepts the first strict increase over four step fractions.
    max_step_mm bounds the smoothed gradient contribution before smoothing
    the updated field. It does not bound the final displacement. This
    routine estimates a detached field, without second-order gradients,
    support guarantees or automatic acceptance of an anatomical mapping.
    """
    steps = index(iterations)
    size = float(max_step_mm)
    if isinstance(iterations, (bool, np.bool_)) or steps < 1:
        raise ValueError("iterations must be a positive integer")
    if isinstance(max_step_mm, (bool, np.bool_)) or not isfinite(size) or size <= 0.:
        raise ValueError("max_step_mm must be finite and positive")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Velocity refinement requires autograd")
    device = fixed.device
    for image, grid in [(fixed, fixed_grid), (moving, moving_grid)]:
        if not isinstance(grid, Grid) or tuple(image.shape) != grid.shape:
            raise ValueError("Image and physical grid shapes must match")
        if min(grid.shape) < 3:
            raise ValueError("Each axis needs at least three samples")
        if image.device != device or image.dtype != torch.float64:
            raise ValueError("Use double precision images on a common device")
        if not image.detach().abs().amax() <= 1.:
            raise ValueError("Expected finite intensities in [-1, 1]")
    fixed, moving = fixed.detach(), moving.detach()
    shape = fixed_grid.shape + (3,)
    if initial is None:
        velocity = fixed.new_zeros(shape)
    else:
        if (tuple(initial.shape) != shape or initial.device != device
                or initial.dtype != torch.float64 or not torch.isfinite(initial).all()):
            raise ValueError("Invalid initial velocity")
        velocity = initial.detach().clone()
    left = Pull(fixed_grid, fixed_grid, np.eye(4), device=device)
    right = Pull(moving_grid, fixed_grid, affine, device=device)
    window = _window(fixed)

    def evaluate(current):
        x = current.detach().requires_grad_(True)
        a = left(fixed, exponentiate(x, fixed_grid, time=-.5))
        b = right(moving, exponentiate(x, fixed_grid, time=.5))
        metric = tensor_local_cc(a, b)
        score = metric.scores.sum().item()
        if not isfinite(score) or not metric.active.any():
            raise ValueError("No usable correlation objective")
        return score, (x, a, b, metric.fixed_gradient, metric.moving_gradient)

    def propose(current, state):
        x, a, b, da, db = state
        gradient, = torch.autograd.grad((a, b), x, (da, db))
        update = _filter(gradient, 1.5, 5) * window
        peak = torch.linalg.vector_norm(update, dim=-1).max().item()
        if not isfinite(peak):
            raise FloatingPointError("Invalid smoothed gradient")
        if peak > 0.:
            update *= size / peak
        result = _filter(current + update, .5, 2) * window
        if not torch.isfinite(result).all():
            raise FloatingPointError("Invalid velocity update")
        return result

    return _search(velocity, steps, evaluate, propose)
