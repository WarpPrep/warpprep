"""Local squared correlation and its intensity derivatives on torch devices."""

from dataclasses import dataclass
from operator import index

import torch
import torch.nn.functional as F


@dataclass
class TensorCorrelation:
    scores: torch.Tensor
    fixed_gradient: torch.Tensor
    moving_gradient: torch.Tensor
    active: torch.Tensor
    evaluated_shape: tuple[int, int, int]
    recentered: int


def _range(x, r):
    indices = []
    occupied = x != 0.
    for i, n in enumerate(x.shape):
        # Reduce high axes first so the remaining indices stay valid on PyTorch 2.0.
        has_signal = occupied
        for axis in (2, 1, 0):
            if axis != i:
                has_signal = has_signal.any(dim=axis)
        nz = torch.nonzero(has_signal, as_tuple=True)[0]
        if not nz.numel():
            return None
        indices.append(slice(max(0, int(nz[0]) - 2*r), min(n, int(nz[-1]) + 2*r + 1)))
    return tuple(indices)


def _sum_axis(x, axis, r):
    if not r:
        return x
    padded = F.pad(x, (0, 0) * (2-axis) + (r, r))
    total = x.clone()
    for i in range(r):
        total += (padded.narrow(axis, i, x.shape[axis])
                  + padded.narrow(axis, 2*r-i, x.shape[axis]))
    return total


def _rescue(x, y, radii, select, moments):
    # Re-evaluate short differences directly in windows near the variance cutoff.
    centers = torch.nonzero(select)
    if len(centers) == 0:
        return 0
    ranges = [torch.arange(-r, r+1, device=x.device) for r in radii]
    offsets = torch.cartesian_prod(*ranges).reshape(-1, 3)
    size = centers.new_tensor(x.shape)
    for c in centers.split(max(1, 262144 // len(offsets))):
        p = c[:, None] + offsets
        keep = ((p >= 0) & (p < size)).all(dim=-1)
        idx = tuple(torch.minimum(size-1, p.clamp_min(0)).unbind(-1))
        samples = keep.sum(dim=1)
        dest = tuple(c.unbind(-1))

        def center(t, mean):
            val = t[idx]
            avg = (val*keep).sum(dim=1) / samples
            mean[dest] = avg
            return (val - avg[:, None])*keep

        mx, my, a, b, cross = moments
        u, v = center(x, mx), center(y, my)
        a[dest] = (u*u).sum(dim=1)
        b[dest] = (v*v).sum(dim=1)
        cross[dest] = (u*v).sum(dim=1)
    return len(centers)


@torch.no_grad()
def tensor_local_cc(fixed, moving, *, radius=2, bounded=False):
    """Return double precision scores and explicit gradients of their sum.

    Match local_squared_correlation's window semantics. Inputs must have
    absolute value <= 1. Attach the returned gradients as upstream vectors
    when differentiating a spatial sampler. The active set is held fixed.
    """
    if isinstance(radius, bool) or index(radius) < 1:
        raise ValueError("Expected a positive integer radius")
    if fixed.ndim != 3 or fixed.shape != moving.shape or not fixed.numel():
        raise ValueError("Provide two matching nonempty scalar images")
    if fixed.device != moving.device:
        raise ValueError("Use one device")
    for t in (fixed, moving):
        if t.dtype not in (torch.float32, torch.float64):
            raise ValueError("Expected float32 or float64 input")
        if not (t.abs().amax() <= 1.):
            raise ValueError("Expected finite values in [-1, 1]")
    r = min(index(radius), max(fixed.shape))
    box = _range(fixed, r) if bounded else (slice(None),)*3
    if box is None:
        blank = [torch.zeros_like(fixed, dtype=torch.float64) for _ in range(3)]
        mask = torch.zeros_like(fixed, dtype=torch.bool)
        return TensorCorrelation(*blank, mask, (0, 0, 0), 0)
    x, y = fixed[box].double(), moving[box].double()
    radii = tuple(min(r, n-1) for n in x.shape)

    def window(t):
        for k, length in enumerate(radii):
            t = _sum_axis(t, k, length)
        return t

    count = window(torch.ones_like(x))
    mx, my = window(x)/count, window(y)/count
    a = window(x*x) - count*mx*mx
    b = window(y*y) - count*my*my
    c = window(x*y) - count*mx*my
    small = torch.minimum(a, b)
    need = (small >= 5e-11*count) & (small <= 1e-8*count)
    corrected = _rescue(x, y, radii, need, (mx, my, a, b, c))
    active = (a > 1e-10*count) & (b > 1e-10*count)
    alpha = torch.where(active, 2*c/(a*b), 0.)
    scores = .5*c*alpha
    summed = window(alpha)

    def gradient(u, v, mu, mv, variance):
        beta = torch.where(active, -2*scores/variance, 0.)
        return summed*v + window(beta)*u - window(alpha*mv + beta*mu)

    def restore(v):
        if v.shape == fixed.shape:
            return v
        arr = v.new_zeros(fixed.shape)
        arr[box] = v
        return arr

    return TensorCorrelation(restore(scores), restore(gradient(x, y, mx, my, a)),
                             restore(gradient(y, x, my, mx, b)), restore(active),
                             tuple(x.shape), corrected)
