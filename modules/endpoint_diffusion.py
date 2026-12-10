"""Quantized Dirichlet mixtures and direct-path velocity supervision."""
from dataclasses import dataclass
import math

import torch


@dataclass
class TriangleBatch:
    image: torch.Tensor
    weights: torch.Tensor  # a:X, b:N, c:Y
    clean: torch.Tensor
    source: torch.Tensor
    noise: torch.Tensor

    @property
    def velocity(self):
        """dZ/da = X - (b*N+c*Y)/(b+c); zero at the terminal X vertex."""
        remaining = self.weights[:, 1:].sum(1, keepdim=True)
        fractions = self.weights[:, 1:] / remaining.clamp_min(torch.finfo(self.weights.dtype).tiny)
        base = (fractions[:, 0, None, None, None].to(self.clean) * self.noise +
                fractions[:, 1, None, None, None].to(self.clean) * self.source)
        return torch.where((remaining > 0).view(-1, 1, 1, 1), self.clean - base, 0)


def quantize_simplex(weights, divisions=100):
    """Round to a simplex grid using integer units that sum to ``divisions``.

    Floor all three coordinates, then give the remaining units to the largest
    fractional remainders. This preserves zeros/vertices and the grid spacing;
    independently rounding then dividing by the sum would not preserve it.
    """
    if not isinstance(divisions, int) or divisions < 1:
        raise ValueError('divisions must be a positive integer')
    if weights.ndim != 2 or weights.shape[1] != 3 or not weights.is_floating_point():
        raise ValueError('weights must be floating-point [B,3] values')
    if not torch.isfinite(weights).all() or (weights < 0).any() or not torch.allclose(
            weights.sum(1), torch.ones_like(weights[:, 0]), atol=1e-6, rtol=0):
        raise ValueError('weights must be finite, nonnegative and sum to one')
    normalized = weights.double() / weights.double().sum(1, keepdim=True)
    scaled = normalized * divisions
    counts = scaled.floor().long()
    remaining = divisions - counts.sum(1)
    order = (scaled-counts).argsort(dim=1, descending=True, stable=True)
    extras = (torch.arange(3, device=weights.device)[None] < remaining[:, None]).long()
    counts = counts + torch.zeros_like(counts).scatter(1, order, extras)
    return counts.to(weights.dtype) / divisions


def validate_triangle_weights(weights, current, mode='editing'):
    """Validate known X/N/Y weights; broadcast one shared three-vector."""
    dtype = torch.float64 if current.dtype == torch.float64 else torch.float32
    weights = torch.as_tensor(weights, device=current.device, dtype=dtype)
    if weights.shape == (3,):
        weights = weights.expand(current.shape[0], -1)
    if weights.shape != (current.shape[0], 3) or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('weights must be finite nonnegative [3] or [B,3] values in X/N/Y order')
    if not torch.allclose(weights.sum(1), torch.ones_like(weights[:, 0]), atol=1e-6, rtol=0):
        raise ValueError('weights must sum to one')
    if mode == 'diffusion' and (weights[:, 2] != 0).any():
        raise ValueError('strict diffusion requires c(Y)=0 in initial weights')
    return weights / weights.sum(1, keepdim=True)


def triangle_training_pair(clean, source, weights=None, noise=None,
                           concentration=(1., 1., 1.), generation_edge=False, grid_divisions=100):
    """Sample Dirichlet ABC and round to the grid before constructing Z/velocity.

    Explicit weights are left unchanged for controlled evaluations. There is no
    separate edge/corner sampler. A source-free batch folds Y weight into noise.
    """
    clean, source = clean.clamp(0, 1), source.to(clean).clamp(0, 1)
    noise = torch.rand_like(clean) if noise is None else noise.to(clean).clamp(0, 1)
    if clean.ndim != 4 or source.shape != clean.shape or noise.shape != clean.shape:
        raise ValueError('clean, source and noise must have the same BCHW shape')
    sampled = weights is None
    if sampled:
        dtype = torch.float64 if clean.dtype == torch.float64 else torch.float32
        alpha = torch.as_tensor(concentration, device=clean.device, dtype=dtype)
        if alpha.shape != (3,) or not torch.isfinite(alpha).all() or (alpha <= 0).any():
            raise ValueError('concentration must contain three finite positive values')
        weights = torch.distributions.Dirichlet(alpha).sample((len(clean),))
    weights = validate_triangle_weights(weights, clean)
    if generation_edge:
        weights = weights.clone()
        weights[:, 1] += weights[:, 2]
        weights[:, 2] = 0
    if sampled:
        unrounded = weights
        weights = quantize_simplex(weights, grid_divisions)
        terminal = (weights[:, 1:] == 0).all(1)
        if bool(terminal.any()):
            # Keep every example: move one grid unit toward whichever of N/Y
            # had the larger weight before rounding (the nearer grid neighbor).
            toward = unrounded[terminal, 1:].argmax(1) + 1
            nearby = torch.zeros_like(weights[terminal])
            nearby[:, 0] = (grid_divisions-1) / grid_divisions
            nearby.scatter_(1, toward[:, None], 1 / grid_divisions)
            weights[terminal] = nearby
    a, b, c = (column.to(clean.dtype).view(-1, 1, 1, 1) for column in weights.unbind(1))
    return TriangleBatch((a*clean+b*noise+c*source).detach(), weights, clean, source, noise)


def different_class_source_indices(labels):
    """Shuffle sources; return None when the batch contains only one class."""
    if labels.ndim != 1:
        raise ValueError('labels must be a vector')
    different = labels[:, None] != labels[None, :]
    if not different.any():
        return None
    indices = torch.randperm(labels.shape[0], device=labels.device)
    same = labels[indices] == labels
    if same.any():
        scores = torch.rand(different.shape, device=labels.device)
        replacements = scores.masked_fill(~different, -1.).argmax(dim=1)
        indices = torch.where(same, replacements, indices)
    return indices


def triangle_step_coefficients(weights, step_size=.05, schedule='linear'):
    """Advance a while preserving the N:Y ratio; sampling is not quantized."""
    if not math.isfinite(step_size) or step_size < 0 or schedule not in {'linear', 'phi'}:
        raise ValueError('step_size must be finite/nonnegative and schedule linear or phi')
    remaining = weights[:, 1:].sum(1)
    delta = remaining.clamp_max(step_size) if schedule == 'linear' else remaining*((3-math.sqrt(5))/2)
    fraction = torch.where(remaining > 0, (remaining-delta).clamp_min(0)/remaining.clamp_min(torch.finfo(weights.dtype).tiny), 0)
    rest = weights[:, 1:] * fraction[:, None]
    next_weights = torch.cat((1-rest.sum(1, keepdim=True), rest), 1)
    return next_weights, delta
