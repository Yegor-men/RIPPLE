"""Shared inspection suite for model behavior, losses and intermediate outputs."""
from dataclasses import dataclass
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from modules.character_data import CharacterImages, PROJECT_ROOT, experiment_folder
from modules.inference import load_checkpoint as load_model_checkpoint
from modules.triangle_sampling import run_triangle_sampling
from modules.velocity_diagnostics import fixed_character_cases, evaluate_triangle_losses, plot_triangle_losses, save_triangle_losses


@dataclass
class InspectionConfig:
    """Inspection controls shared by character datasets; class IDs refer to the checkpoint vocabulary."""
    DATA_ROOT: Path = PROJECT_ROOT/'data'  # Downloaded character-image cache.
    MODEL_DIR: Path | None = None  # Checkpoint folder; derived from the dataset when unspecified.
    FIGURE_DIR: Path | None = None  # Export folder for inspection figures and numeric maps.
    MODEL_PATH: Path | None = None  # Checkpoint path; None selects the newest checkpoint in MODEL_DIR.
    CONDITIONER_PATH: Path | None = None  # Vocabulary-weight path; None derives it from the selected checkpoint.
    CONFIG_PATH: Path | None = None  # Model-configuration path; None derives it from the selected checkpoint.
    DEVICE: str = 'cuda'  # Compute device used to inspect the selected checkpoint.
    SEED: int = 0  # Random seed for reproducible inspection inputs.
    SHOW_FIGURES: bool = True  # Whether inspection figures open in blocking plot windows.
    SAVE_FIGURES: bool = False  # Whether inspection figures and diagnostic measurements are exported.
    SAMPLE_STEP_SIZE: float = 0.05  # Coefficient progress per linear step; phi derives progress from remaining mass.
    SAMPLE_NUM_STEPS: int = 20  # Maximum integration iterations for each inspected example.
    SAMPLE_SCHEDULE: str = 'linear'  # Progress rule: linear advances a fixed amount; phi geometrically reduces remaining mass.
    SAMPLE_CFG_SCALE: float = 4.  # Conditional-minus-null velocity multiplier used by the inspection sampler.
    RUN_RESOLUTION_EXPERIMENTS: bool = True  # Whether square-resolution generation checks run.
    RUN_ASPECT_RATIO_EXPERIMENTS: bool = True  # Whether rectangular-generation checks run.
    RUN_EDITING_EXPERIMENTS: bool = True  # Whether source-to-target editing comparisons run.
    SQUARE_SIZES: tuple = (28, 64)  # Square output resolutions, in pixels, used to test resolution generalization.
    GENERATION_SAMPLES_PER_CLASS: int = 1  # Number of generated examples displayed for each selected class.
    ASPECT_BASE_SIZE: int = 28  # Square-root pixel budget used when choosing aspect-ratio dimensions.
    ASPECT_RATIOS: tuple = ((3, 4), (4, 3), (1, 2), (2, 1))  # Requested width-to-height ratios for rectangular generation.
    EDIT_SIZE: int = 28  # Spatial resolution of source images used for editing inspection.
    EDIT_SHIFTS: tuple = tuple(range(1, 10))  # Offsets cycling targets through the configured class list.
    EDIT_SOURCE_RANK: int = 0  # Held-out example index selected within each source class.
    EDIT_NOISE_FRACTIONS: tuple = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)  # Fraction of uniform noise mixed into each source image.
    GENERATION_TRACE_CLASSES: tuple = (5, 7)  # Selected class IDs for complete generation traces.
    EDIT_TRACE_PAIRS: tuple = ((5, 6), (3, 8), (6, 5), (8, 3))  # Source/target class IDs selected for complete intermediate-state traces.
    EDIT_TRACE_NOISE_FRACTIONS: tuple = (0.0, 0.25, 0.75)  # Noise levels at which selected editing pairs produce full traces.
    SHOW_TRIANGLE_TRACES: bool = True  # Whether nominal coefficient trajectories are displayed.
    SHOW_VELOCITY_TRACES: bool = True  # Whether intermediate pixels and velocity predictions are displayed.
    RUN_TRIANGLE_LOSS_EXPERIMENTS: bool = True  # Whether fixed-triplet on/off-grid coefficient error maps are evaluated.
    TRIANGLE_LOSS_PAIRS: tuple = ((5, 7), (3, 8))  # Held-out target/source class IDs defining fixed X/N/Y loss-map triplets.
    TRIANGLE_LOSS_DIVISIONS: int = 20  # Loss-map mesh density; must divide the checkpoint coefficient-grid resolution.
    TRIANGLE_LOSS_BATCH_SIZE: int = 8  # Coefficient probes evaluated together during loss-map sweeps.
    TRIANGLE_LOSS_SEED: int = 12345  # Local seed fixing the diagnostic noise fields.
    TRIANGLE_LOSS_SPLIT_RGB: bool = False  # Whether separate color-channel loss maps are displayed.
    DATASET_NAME: str = 'MNIST'  # Dataset namespace used for checkpoints and held-out images.
    CLASS_IDS: tuple = tuple(range(10))  # Selected checkpoint class IDs used in generation and cyclic editing.
    SHOW_PROGRESS: bool = True  # Whether each inspected generation displays its integration progress.
    SHOW_LOSS_CURVES: bool = True  # Whether saved optimizer-step and validation histories are plotted.

    def __post_init__(self):
        folder = experiment_folder(self.DATASET_NAME)
        if self.MODEL_DIR is None: self.MODEL_DIR = folder/'models'/'ripple'
        if self.FIGURE_DIR is None: self.FIGURE_DIR = folder/'media'/'inspection'


DEFAULT_CONFIG = InspectionConfig()


def set_seed(seed):
    if seed >= 0:
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def load_checkpoint(device, *, cfg=DEFAULT_CONFIG):
    model,conditioner,config,path = load_model_checkpoint(cfg.MODEL_DIR,cfg.DATASET_NAME,device,
        cfg.MODEL_PATH,cfg.CONDITIONER_PATH,cfg.CONFIG_PATH)
    model_config = config['model']
    print(f'Loaded checkpoint: {path}')
    print(f'Attention: {model.d_channels}-wide pixels ↔ {model.token_count} active text/PAD slots (RoPE); no learned image latents')
    print(f'Pixel/workspace communication: {model.block_count} sets × {model.processor_repeats} repeats; one velocity head')
    print('Checkpoint training pixel sizes:', config.get('training', {}).get('image_sizes', [config.get('image_size')]))
    model_config = dict(model_config, coefficient_grid_divisions=config.get('training', {}).get('coefficient_grid_divisions', 100), training_image_size=config.get('image_size', cfg.EDIT_SIZE))
    return (model, conditioner, model_config)


def class_labels(count_per_class, device, *, cfg=DEFAULT_CONFIG):
    if count_per_class < 1:
        raise ValueError('count_per_class must be positive')
    return torch.tensor(cfg.CLASS_IDS, device=device, dtype=torch.long).repeat_interleave(count_per_class)


def aspect_size(width_ratio, height_ratio, base_size=128):
    """Return (height,width) near base_size**2 pixels, with approximate requested ratio."""
    if any((not math.isfinite(value) or value <= 0 for value in (width_ratio, height_ratio, base_size))):
        raise ValueError('Ratios and base size must be finite and positive')
    ratio = width_ratio / height_ratio
    width = max(1, round(base_size * math.sqrt(ratio)))
    height = max(1, round(base_size / math.sqrt(ratio)))
    return (height, width)


def make_editing_inputs(clean, noise_fractions, noise=None):
    """Use one noise realization per source across all noise fractions.

    Returns [fractions * sources,C,H,W], grouped by noise fraction, then source.
    """
    if clean.ndim != 4 or clean.shape[0] == 0:
        raise ValueError('clean must have nonempty shape [B,C,H,W]')
    noise = torch.rand_like(clean) if noise is None else noise.to(clean)
    if noise.shape != clean.shape:
        raise ValueError('noise must have the same shape as clean')
    fractions = torch.as_tensor(noise_fractions, device=clean.device, dtype=clean.dtype)
    if fractions.ndim != 1 or fractions.numel() == 0 or (not torch.isfinite(fractions).all()) or ((fractions < 0) | (fractions > 1)).any():
        raise ValueError('noise fractions must be a nonempty sequence in [0,1]')
    alpha = fractions.view(-1, 1, 1, 1, 1)
    return ((1 - alpha) * clean.unsqueeze(0) + alpha * noise.unsqueeze(0)).flatten(0, 1)


def cyclic_edit_labels(source_labels, shift, *, cfg=DEFAULT_CONFIG):
    if not 1 <= shift < len(cfg.CLASS_IDS):
        raise ValueError('Editing shift must select a different configured class')
    ids = torch.tensor(cfg.CLASS_IDS, device=source_labels.device)
    matches = source_labels[:, None] == ids[None]
    if not matches.any(1).all():
        raise ValueError('Source labels must be present in CLASS_IDS')
    return ids[(matches.long().argmax(1) + shift) % len(ids)]


def load_edit_sources(device, image_channels=3, *, cfg=DEFAULT_CONFIG):
    dataset = CharacterImages(cfg.DATASET_NAME, train=False, root=cfg.DATA_ROOT, channels=image_channels)
    indices = [int((dataset.targets == label).nonzero().flatten()[cfg.EDIT_SOURCE_RANK]) for label in cfg.CLASS_IDS]
    images = torch.stack([dataset[index][0] for index in indices]).to(device)
    return torch.nn.functional.interpolate(images, size=(cfg.EDIT_SIZE, cfg.EDIT_SIZE), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)


def show_velocity_trace(result, sample_index, title, name, *, cfg=DEFAULT_CONFIG):
    """Pixel evolution plus signed conditional/null/guided velocity diagnostics."""
    steps = len(result.image_trace) - 1
    rows = [('Conditional velocity', result.positive_velocity_trace), ('Null velocity', result.null_velocity_trace), ('Guided velocity', result.velocity_trace)]
    fig, axes = plt.subplots(4, steps + 1, figsize=(1.35 * (steps + 1), 6.8), squeeze=False)
    for step, state in enumerate(result.image_trace):
        draw_pixels(axes[0, step], state[sample_index])
        axes[0, step].set_title(f'Step {step}', fontsize=8)
        if step < steps:
            a, b, c = result.weights_trace[step][sample_index].tolist()
            axes[0, step].set_title(f'Step {step}\na={a:.3g}, b={b:.3g}, c={c:.3g}', fontsize=7)
        for row, (_, trace) in enumerate(rows, 1):
            if step == steps:
                axes[row, step].axis('off')
                continue
            velocity = trace[step][sample_index].float()
            axes[row, step].imshow(velocity.mean(0).numpy(), cmap='coolwarm', vmin=-1, vmax=1)
            axes[row, step].set(xticks=[], yticks=[], title=f'RMS {velocity.square().mean().sqrt():.3g}')
    axes[0, 0].set_ylabel('State Z')
    for row, (label, _) in enumerate(rows, 1):
        axes[row, 0].set_ylabel(label)
    fig.suptitle(f'{title}\nVelocity colors: mean across RGB, blue=-1 / white=0 / red=+1; RGB-mean signed velocity')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    present_figure(fig, name, cfg=cfg)


def present_figure(fig, name, *, cfg=DEFAULT_CONFIG):
    if cfg.SAVE_FIGURES:
        cfg.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(cfg.FIGURE_DIR / f'{name}.png', dpi=150, bbox_inches='tight')
    if cfg.SHOW_FIGURES:
        plt.show()
    plt.close(fig)


def draw_pixels(ax, image):
    """Show pixel states in RGB."""
    image = image.detach().cpu().clamp(0, 1)
    pixels = (image[0] if image.shape[0] == 1 else image.permute(1, 2, 0)).numpy()
    ax.imshow(pixels, cmap='gray', vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])


def show_generation_grid(images, labels, title, name, *, cfg=DEFAULT_CONFIG):
    rows = cfg.GENERATION_SAMPLES_PER_CLASS
    fig, axes = plt.subplots(rows, len(cfg.CLASS_IDS), figsize=(15, 2.4 * rows), squeeze=False)
    for index, (image, label) in enumerate(zip(images, labels)):
        ax = axes[index % rows, cfg.CLASS_IDS.index(int(label))]
        draw_pixels(ax, image)
        if index % rows == 0:
            ax.set_title(str(int(label)))
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    present_figure(fig, name, cfg=cfg)


def abc_to_triangle(weights):
    """Barycentric display coordinates: a*X + b*N + c*Y, never image-space PCA."""
    weights = torch.as_tensor(weights).detach().float().cpu()
    if weights.shape[-1] != 3:
        raise ValueError('Expected coefficients in a (X), b (N), c (Y) order')
    return torch.stack((weights[..., 2] + 0.5 * weights[..., 0], math.sqrt(3) / 2 * weights[..., 0]), -1)


def show_edit_grid(sources, inputs, control, outputs, noise_fraction, *, cfg=DEFAULT_CONFIG):
    shifts = list(outputs)
    rows = [sources, inputs, control] + [outputs[shift] for shift in shifts]
    row_names = ['Source', 'Input Z', 'Same-class control'] + [f'Shift +{shift}' for shift in shifts]
    fig, axes = plt.subplots(len(rows), len(cfg.CLASS_IDS), figsize=(max(6, len(cfg.CLASS_IDS) * 1.6), len(rows) * 1.5), squeeze=False)
    for row, images in enumerate(rows):
        for column, image in enumerate(images):
            draw_pixels(axes[row, column], image)
            label = cfg.CLASS_IDS[column]
            if row == 0:
                axes[row, column].set_title(f'Class {label}')
            elif row >= 3:
                target = cfg.CLASS_IDS[(column + shifts[row - 3]) % len(cfg.CLASS_IDS)]
                axes[row, column].set_title(f'{label} → {target}', fontsize=8)
        axes[row, 0].set_ylabel(row_names[row], fontsize=8)
    fig.suptitle(f'{cfg.DATASET_NAME} editing | noise fraction={noise_fraction:g} | {cfg.SAMPLE_NUM_STEPS} steps | CFG={cfg.SAMPLE_CFG_SCALE:g}')
    fig.tight_layout(rect=(0.03, 0, 1, 0.94))
    present_figure(fig, f'editing_noise_{noise_fraction:g}', cfg=cfg)


def run_square_resolution_trajectories(model, conditioner, model_config, device, *, cfg=DEFAULT_CONFIG):
    for size in cfg.SQUARE_SIZES:
        print(f'Resolution experiment: {size}×{size}')
        run_generation_case(model, conditioner, device, size, size, f'Resolution generalization | {size}×{size}', f'resolution_{size}', cfg=cfg)


def run_aspect_ratio_grid(model, conditioner, model_config, device, *, cfg=DEFAULT_CONFIG):
    for ratio_width, ratio_height in cfg.ASPECT_RATIOS:
        height, width = aspect_size(ratio_width, ratio_height, cfg.ASPECT_BASE_SIZE)
        divisor = math.gcd(width, height)
        title = f'Aspect ratio | requested W:H={ratio_width}:{ratio_height}; actual {width // divisor}:{height // divisor}\n{width}w×{height}h = {width * height:,} pixels (budget {cfg.ASPECT_BASE_SIZE ** 2:,})'
        print(title.replace('\n', ' | '))
        run_generation_case(model, conditioner, device, height, width, title, f'aspect_{ratio_width}_{ratio_height}_{width}x{height}', cfg=cfg)


@torch.no_grad()
def sample_with_labels(model, conditioner, initial, labels, return_trace=False, mode='diffusion', initial_weights=None, *, cfg=DEFAULT_CONFIG):
    return run_triangle_sampling(model, initial, conditioner(labels), conditioner(torch.full_like(labels, conditioner.num_classes)), num_steps=cfg.SAMPLE_NUM_STEPS, step_size=cfg.SAMPLE_STEP_SIZE, schedule=cfg.SAMPLE_SCHEDULE, cfg_scale=cfg.SAMPLE_CFG_SCALE, return_trace=return_trace, mode=mode, initial_weights=initial_weights, progress=cfg.SHOW_PROGRESS, progress_desc=f'{cfg.DATASET_NAME} inspection')


def show_triangle_trace(result, sample_index, title, name, *, cfg=DEFAULT_CONFIG):
    """Nominal scheduler coordinates, not an image-space projection or fit."""
    weights = torch.stack([value[sample_index] for value in result.weights_trace] + [result.final_weights[sample_index]])
    points = abc_to_triangle(weights)
    vertices = abc_to_triangle(torch.eye(3))
    fig, (triangle, curves) = plt.subplots(1, 2, figsize=(12, 5))
    boundary = vertices[[0, 1, 2, 0]]
    triangle.plot(boundary[:, 0], boundary[:, 1], color='.5')
    triangle.plot(points[:, 0], points[:, 1], color='tab:blue')
    dots = triangle.scatter(points[:, 0], points[:, 1], c=range(len(points)), cmap='viridis', s=25)
    for label, vertex in zip(('X / a', 'N / b', 'Y / c'), vertices):
        triangle.annotate(label, vertex.tolist(), xytext=(0, 8), textcoords='offset points', ha='center')
    triangle.set(xlim=(-0.1, 1.1), ylim=(-0.1, 1.0), aspect='equal', title='Nominal X/N/Y coordinates')
    triangle.axis('off')
    fig.colorbar(dots, ax=triangle, label='Step')
    for index, label in enumerate(('a / X', 'b / N', 'c / Y')):
        curves.plot(range(len(weights)), weights[:, index], label=label)
    curves.set(xlabel='Step', ylabel='Tracked weight', ylim=(-0.03, 1.03))
    curves.grid(alpha=0.2)
    curves.legend()
    fig.suptitle(f'{title}\nScheduler progress; includes final weights. Model error and CFG can change the actual image path.')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    present_figure(fig, name, cfg=cfg)


@torch.no_grad()
def run_generation_case(model, conditioner, device, height, width, title, name, *, cfg=DEFAULT_CONFIG):
    labels = class_labels(cfg.GENERATION_SAMPLES_PER_CLASS, device, cfg=cfg)
    initial = torch.rand(len(labels), model.c_channels, height, width, device=device)
    capture = cfg.SHOW_VELOCITY_TRACES or cfg.SHOW_TRIANGLE_TRACES
    result = sample_with_labels(model, conditioner, initial, labels, return_trace=capture, cfg=cfg)
    show_generation_grid(result.samples.float().cpu(), labels.cpu(), title, name, cfg=cfg)
    if capture:
        for label in cfg.GENERATION_TRACE_CLASSES:
            indices = (labels == label).nonzero().flatten()
            if not indices.numel():
                continue
            index = int(indices[0])
            if cfg.SHOW_VELOCITY_TRACES:
                show_velocity_trace(result, index, f'{title} | generate {label}', f'{name}_{label}_velocity', cfg=cfg)
            if cfg.SHOW_TRIANGLE_TRACES:
                show_triangle_trace(result, index, f'{title} | generate {label}', f'{name}_{label}_triangle', cfg=cfg)


@torch.no_grad()
def run_editing_experiments(model, conditioner, model_config, device, *, cfg=DEFAULT_CONFIG):
    shifts = [shift for shift in cfg.EDIT_SHIFTS if 0 < shift < len(cfg.CLASS_IDS)]
    if not shifts:
        print('Editing inspection needs at least two selected classes and a valid cycle shift')
        return
    pixels = load_edit_sources(device, model_config['image_channels'], cfg=cfg)
    noise = torch.rand_like(pixels)
    inputs = make_editing_inputs(pixels, cfg.EDIT_NOISE_FRACTIONS, noise).reshape(len(cfg.EDIT_NOISE_FRACTIONS), *pixels.shape)
    source_labels = torch.tensor(cfg.CLASS_IDS, device=device)
    for level, fraction in enumerate(cfg.EDIT_NOISE_FRACTIONS):
        print(f'Cyclic editing: noise={fraction:g}; {len(shifts) * len(cfg.CLASS_IDS)} source/target pairs')
        initial, weights = (inputs[level], (0.0, fraction, 1 - fraction))
        control = sample_with_labels(model, conditioner, initial, source_labels, mode='editing', initial_weights=weights, cfg=cfg)
        outputs = {}
        for shift in shifts:
            labels = cyclic_edit_labels(source_labels, shift, cfg=cfg)
            pairs = [(source, target) for source, target in cfg.EDIT_TRACE_PAIRS if source in cfg.CLASS_IDS and target in cfg.CLASS_IDS and (int(cyclic_edit_labels(torch.tensor([source]), shift, cfg=cfg)[0]) == target)]
            capture = (cfg.SHOW_VELOCITY_TRACES or cfg.SHOW_TRIANGLE_TRACES) and bool(pairs) and any((math.isclose(fraction, value) for value in cfg.EDIT_TRACE_NOISE_FRACTIONS))
            result = sample_with_labels(model, conditioner, initial, labels, return_trace=capture, mode='editing', initial_weights=weights, cfg=cfg)
            outputs[shift] = result.samples.float().cpu()
            if capture:
                for source, target in pairs:
                    title = f'Edit {source} → {target} | {cfg.EDIT_SIZE}px | noise={fraction:g}'
                    prefix = f'edit_{source}_{target}_noise_{fraction:g}'
                    if cfg.SHOW_VELOCITY_TRACES:
                        show_velocity_trace(result, cfg.CLASS_IDS.index(source), title, prefix + '_velocity', cfg=cfg)
                    if cfg.SHOW_TRIANGLE_TRACES:
                        show_triangle_trace(result, cfg.CLASS_IDS.index(source), title, prefix + '_triangle', cfg=cfg)
        show_edit_grid(pixels.cpu(), initial.cpu(), control.samples.float().cpu(), outputs, fraction, cfg=cfg)


def run_triangle_loss_experiments(model, conditioner, config, device, *, cfg=DEFAULT_CONFIG):
    dataset = CharacterImages(cfg.DATASET_NAME, train=False, root=cfg.DATA_ROOT, channels=config['image_channels'])
    cases = fixed_character_cases(dataset, cfg.TRIANGLE_LOSS_PAIRS, config['training_image_size'], cfg.TRIANGLE_LOSS_SEED)
    print(f'{cfg.DATASET_NAME} triangle velocity-loss sweep: {len(cases)} fixed triplets', flush=True)
    use_bf16 = torch.device(device).type == 'cuda' and torch.cuda.is_bf16_supported()
    results = evaluate_triangle_losses(model, conditioner, cases, device, divisions=cfg.TRIANGLE_LOSS_DIVISIONS, training_divisions=config['coefficient_grid_divisions'], batch_size=cfg.TRIANGLE_LOSS_BATCH_SIZE, use_bf16=use_bf16)
    title = f'{cfg.DATASET_NAME} held-out velocity loss across ABC'
    figure = save_triangle_losses(results, cfg.FIGURE_DIR, 'triangle_velocity_losses', title=title, split_rgb=cfg.TRIANGLE_LOSS_SPLIT_RGB) if cfg.SAVE_FIGURES else plot_triangle_losses(results, title, cfg.TRIANGLE_LOSS_SPLIT_RGB)
    try:
        if cfg.SHOW_FIGURES:
            plt.show()
    finally:
        plt.close(figure)


def show_loss_curves(*, cfg=DEFAULT_CONFIG):
    import numpy as np
    folder = Path(cfg.MODEL_PATH).parent if cfg.MODEL_PATH else cfg.MODEL_DIR
    histories = {}
    for key, filename in (('steps', 'step_losses.json'), ('epochs', 'history.json')):
        path = folder / filename
        histories[key] = json.loads(path.read_text()) if path.exists() else []
    if not any(histories.values()):
        print(f'No saved training-loss history in {folder}')
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    steps = histories['steps']
    if steps:
        positions = [r['step'] for r in steps]
        window = min(100,len(steps))
        average = lambda values: np.convolve(values,np.ones(window)/window,mode='valid')
        axes[0].plot(positions, [r['loss'] for r in steps], label='Training / batch', alpha=0.2)
        axes[0].plot(positions[window-1:],average([r['loss'] for r in steps]),label=f'Training / {window}-step mean')
        for channel in ('R', 'G', 'B'):
            axes[1].plot(positions[window-1:],average([r[channel] for r in steps]),label=f'{channel} / {window}-step mean')
    epochs = histories['epochs']
    if epochs:
        axes[0].plot([r.get('step', r['epoch']) for r in epochs], [r['validation_loss'] for r in epochs], 'o-', label='EMA validation')
    for axis in axes:
        axis.set(xlabel='Optimizer step', ylabel='Velocity MSE')
        axis.grid(alpha=0.2)
        if axis.lines:
            axis.legend()
    axes[0].set_title('Total error')
    axes[1].set_title('Color-channel error')
    fig.suptitle(f'{cfg.DATASET_NAME} saved training history')
    fig.tight_layout()
    present_figure(fig, 'training_loss_history', cfg=cfg)


def main(*, cfg=DEFAULT_CONFIG):
    set_seed(cfg.SEED)
    device = torch.device(cfg.DEVICE if cfg.DEVICE != 'cuda' or torch.cuda.is_available() else 'cpu')
    model, conditioner, config = load_checkpoint(device, cfg=cfg)
    if any((label < 0 or label >= config['num_classes'] for label in cfg.CLASS_IDS)):
        raise ValueError('Inspection class IDs must belong to the checkpoint vocabulary')
    if cfg.SHOW_LOSS_CURVES:
        show_loss_curves(cfg=cfg)
    if cfg.RUN_TRIANGLE_LOSS_EXPERIMENTS:
        run_triangle_loss_experiments(model, conditioner, config, device, cfg=cfg)
    if cfg.RUN_RESOLUTION_EXPERIMENTS:
        run_square_resolution_trajectories(model, conditioner, config, device, cfg=cfg)
    if cfg.RUN_ASPECT_RATIO_EXPERIMENTS:
        run_aspect_ratio_grid(model, conditioner, config, device, cfg=cfg)
    if cfg.RUN_EDITING_EXPERIMENTS:
        run_editing_experiments(model, conditioner, config, device, cfg=cfg)
