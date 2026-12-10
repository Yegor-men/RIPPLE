"""Pixel-space velocity integration with externally tracked ABC coefficients."""
from dataclasses import dataclass, field
import math

import torch
from tqdm.auto import tqdm
from modules.endpoint_diffusion import triangle_step_coefficients, validate_triangle_weights


@dataclass
class TriangleSamplingResult:
    samples: torch.Tensor
    step_size: float = .05
    schedule: str = 'linear'
    mode: str = 'editing'
    image_trace: list[torch.Tensor] = field(default_factory=list)
    positive_velocity_trace: list[torch.Tensor] = field(default_factory=list)
    null_velocity_trace: list[torch.Tensor] = field(default_factory=list)
    velocity_trace: list[torch.Tensor] = field(default_factory=list)
    update_trace: list[torch.Tensor] = field(default_factory=list)
    weights_trace: list[torch.Tensor] = field(default_factory=list)
    progress_trace: list[torch.Tensor] = field(default_factory=list)
    final_weights: torch.Tensor | None = None


@torch.no_grad()
def run_triangle_sampling(model, initial_image, positive_text_conditioning=None,
                          negative_text_conditioning=None, num_steps=20, cfg_scale=1.,
                          device=None, return_trace=False, step_size=.05, schedule='linear',
                          mode='editing', initial_weights=None, progress=False, progress_desc='Velocity integration',
                          step_callback=None):
    """Guide velocities, advance nominal ABC, and preserve the starting N:Y ratio.

    ABC always enters the model explicitly, with the same values for both CFG
    branches. Coefficients describe scheduler progress, not a fitted image
    reconstruction. Only training coefficients are quantized, not these steps.
    """
    if not isinstance(num_steps, int) or num_steps < 1 or not math.isfinite(cfg_scale):
        raise ValueError('num_steps must be positive and cfg_scale finite')
    if mode not in {'diffusion', 'editing'}:
        raise ValueError('mode must be diffusion or editing')
    if not math.isfinite(step_size) or step_size < 0 or schedule not in {'linear', 'phi'}:
        raise ValueError('step_size must be finite/nonnegative and schedule linear or phi')
    if initial_image.ndim != 4 or min(initial_image.shape) < 1 or not torch.isfinite(initial_image).all():
        raise ValueError('initial_image must be finite nonempty BCHW pixels')
    device = device or initial_image.device
    model = model.to(device).eval()
    image = initial_image.to(device).clamp(0, 1)
    weights = validate_triangle_weights([0.,1.,0.] if initial_weights is None else initial_weights, image, mode)
    positive = positive_text_conditioning.to(device) if positive_text_conditioning is not None else None
    negative = negative_text_conditioning.to(device) if negative_text_conditioning is not None else None
    result = TriangleSamplingResult(image, step_size=step_size, schedule=schedule, mode=mode)
    cpu = lambda value: value.detach().cpu().clone()
    if return_trace:
        result.image_trace.append(cpu(image))
    steps = range(num_steps)
    if progress and step_callback is None:
        steps = tqdm(steps, desc=progress_desc, leave=False, unit='step')
    for step in steps:
        if positive is not None and negative is not None and (cfg_scale != 1 or return_trace):
            null, conditioned = model(image, [negative, positive], coefficients=weights)
        else:
            conditioned = model(image, positive if positive is not None else negative, coefficients=weights)[0]
            null = conditioned
        next_weights, progress = triangle_step_coefficients(weights, step_size, schedule)
        velocity = null + cfg_scale*(conditioned-null)
        update = progress.to(image.dtype)[:, None, None, None]*velocity
        image = (image+update).clamp(0, 1)
        if return_trace:
            result.image_trace.append(cpu(image))
            for trace, value in ((result.positive_velocity_trace, conditioned), (result.null_velocity_trace, null),
                                 (result.velocity_trace, velocity), (result.update_trace, update),
                                 (result.weights_trace, weights), (result.progress_trace, progress)):
                trace.append(cpu(value))
        weights = next_weights
        if step_callback is not None:
            step_callback(step + 1, num_steps)
    result.samples, result.final_weights = image, cpu(weights)
    return result
