"""Shared character-model training, EMA evaluation, loss plots and checkpoints."""
import argparse
import copy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from filelock import FileLock, Timeout
from torch.utils.data import DataLoader
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from modules.character_data import CharacterImages, PROJECT_ROOT, experiment_folder
from modules.inference import build_model_from_config, infer_sidecar_path, load_checkpoint_config
from modules.endpoint_diffusion import triangle_training_pair, different_class_source_indices
from modules.triangle_sampling import run_triangle_sampling
from modules.velocity_diagnostics import fixed_character_cases, evaluate_triangle_losses, save_triangle_losses


@dataclass
class TrainingConfig:
    """Dataset-specific defaults; command-line options override the corresponding settings."""
    DATA_ROOT: Path = PROJECT_ROOT / 'data'  # Cache containing downloaded dataset images.
    MODEL_DIR: Path | None = None  # Output folder; derived from the dataset when unspecified.
    RESUME_TRAINING: bool = True  # Continue from the latest complete checkpoint in the output folder.
    DATASET_NAME: str = 'MNIST'  # Dataset used to construct class-conditioned character examples.
    IMAGE_SIZE: int = 28  # Spatial size of training images in pixels.
    IMAGE_CHANNELS: int = 3  # Number of color values in each image token.
    D_CHANNELS: int = 512  # Width of image and workspace feature vectors.
    TOKEN_COUNT: int = 10  # Number of active conditioning slots, including left padding.
    NUM_HEADS: int | None = None  # Workspace attention heads; None derives the count from feature width.
    BLOCK_COUNT: int = 6  # Number of independently parameterized preprocess/read/postprocess/write blocks.
    PROCESSOR_REPEATS: int = 1  # Number of passes through the same block stack, carrying both states forward.
    READ_HEADS: int | None = None  # Image-to-workspace heads; None uses the resolved workspace head count.
    WRITE_HEADS: int | None = None  # Workspace-to-image heads; None uses the resolved workspace head count.
    POS_FREQ: int = 6  # Fourier frequencies per image-coordinate axis.
    COORDINATE_JITTER: float = 1.0  # Training coordinate jitter as a fraction of a pixel-cell width.
    MLP_DROPOUT: float = 0.1  # Dropout probability inside the per-token MLP and at residual outputs.
    ATTENTION_DROPOUT: float = 0.0  # Dropout probability applied to attention weights during training.
    COEFFICIENT_FREQUENCIES: int = 6  # Fourier frequencies used to encode each ABC coefficient.
    QUERY_CHUNK_SIZE: int = 4096  # Pixels processed together by each workspace-to-image write chunk.
    EPOCHS: int = 20  # Number of complete passes through the training examples.
    BATCH_SIZE: int = 32  # Images contributing to one optimizer update.
    EVAL_BATCH_SIZE: int = 1  # Held-out images evaluated together for validation loss.
    NUM_WORKERS: int = 2  # Background DataLoader worker processes.
    LR: float = 0.0001  # AdamW learning rate.
    LOCAL_FEATURES: bool = True  # Use neighborhood features and a zero-initialized velocity MLP.
    GRADIENT_LOSS_WEIGHT: float = 0.1  # Weight on spatial differences of the velocity error.
    EMA_DECAY: float = 0.999  # Retention factor for the model and vocabulary moving averages.
    CONDITION_DROPOUT: float = 0.1  # Probability of replacing the class token with padding during training.
    DIRICHLET_CONCENTRATION: tuple = (1.0, 1.0, 1.0)  # Shape parameters controlling the sampled X/N/Y mixture distribution.
    SAMPLE_STEPS: int = 20  # Maximum velocity integration iterations used in epoch previews.
    SAMPLE_STEP_SIZE: float = 0.05  # Progress in a per linear step; phi derives its progress from remaining mass.
    SAMPLE_SCHEDULE: str = 'linear'  # Progress rule: linear advances a fixed amount; phi reduces remaining mass geometrically.
    CFG_SCALE: float = 4.0  # Multiplier of conditional-minus-null velocity in epoch previews.
    PLOT_EVERY: int = 1000  # Optimizer-step interval for training-loss windows and exports.
    SHOW_PLOTS: bool = True  # Whether training figures open in blocking plot windows.
    TRIANGLE_LOSS_EVERY: int = 1000  # Optimizer-step interval for EMA loss-map evaluation; zero disables it.
    TRIANGLE_LOSS_DIVISIONS: int = 20  # Loss-map subdivisions per triangle side.
    TRIANGLE_LOSS_BATCH_SIZE: int = 8  # Coefficient probes evaluated together during a loss-map sweep.
    TRIANGLE_LOSS_PAIRS: tuple = ((5, 7), (3, 8))  # Held-out target/source class IDs used for repeatable loss maps.
    TRIANGLE_LOSS_SEED: int = 12345  # Local random seed fixing the diagnostic noise fields.
    TRIANGLE_LOSS_SPLIT_RGB: bool = False  # Whether loss maps show separate color-channel panels.
    NUM_CLASSES: int = 10  # Class count, replaced with the dataset vocabulary size when training starts.
    CLASS_IDS: tuple = tuple(range(10))  # Class IDs rendered in epoch preview grids.

    def __post_init__(self):
        if self.MODEL_DIR is None:
            self.MODEL_DIR = experiment_folder(self.DATASET_NAME) / 'models' / 'ripple'


DEFAULT_CONFIG = TrainingConfig()


def resize_image(image, height=DEFAULT_CONFIG.IMAGE_SIZE, width=None):
    return torch.nn.functional.interpolate(image, size=(height, height if width is None else width), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)


def build_triangle_pair(image, labels, weights=None, *, cfg=DEFAULT_CONFIG):
    indices = different_class_source_indices(labels)
    source = image if indices is None else image[indices]
    return triangle_training_pair(image, source, weights=weights, concentration=cfg.DIRICHLET_CONCENTRATION, generation_edge=indices is None)


def prediction_loss(model, conditioner, image, labels, condition_dropout=DEFAULT_CONFIG.CONDITION_DROPOUT, return_components=False, *, return_gradients=False, cfg=DEFAULT_CONFIG):
    batch = build_triangle_pair(image, labels, cfg=cfg)
    dropped = torch.where(torch.rand_like(labels, dtype=torch.float32) < condition_dropout, conditioner.num_classes, labels)
    prediction = model(batch.image, conditioner(dropped), coefficients=batch.weights)[0]
    error = prediction - batch.velocity
    squared_error = error.square()
    loss = squared_error.mean()
    if cfg.GRADIENT_LOSS_WEIGHT or return_gradients:
        gradients = torch.stack([
            error.diff(dim=axis).square().mean() if error.shape[axis] > 1 else loss.new_zeros(())
            for axis in (-1, -2)
        ])
        if cfg.GRADIENT_LOSS_WEIGHT:
            loss = loss + cfg.GRADIENT_LOSS_WEIGHT * gradients.sum()
    if return_components or return_gradients:
        channels = squared_error.detach().mean((0, 2, 3))
        if return_gradients:
            channels = torch.cat((channels, gradients.detach()))
        return loss, channels
    return loss


@torch.no_grad()
def update_ema(source, target, decay=DEFAULT_CONFIG.EMA_DECAY):
    source_state = source.state_dict()
    for name, value in target.state_dict().items():
        current = source_state[name]
        if value.is_floating_point():
            value.lerp_(current, 1 - decay)
        else:
            value.copy_(current)


def checkpoint_config(model_settings=None, *, cfg=DEFAULT_CONFIG):
    settings = dict(architecture='ripple_velocity_adaln_v2', image_channels=cfg.IMAGE_CHANNELS, output_mode='velocity', output_bound='tanh(raw)', coefficient_frequencies=cfg.COEFFICIENT_FREQUENCIES, stage_order=['preprocess', 'read', 'postprocess', 'write'], shared_process=False, modulation='Independent attention/MLP scale, shift and residual gate per stage; AdaLN-Zero', d_channels=cfg.D_CHANNELS, num_heads=cfg.NUM_HEADS, block_count=cfg.BLOCK_COUNT, processor_repeats=cfg.PROCESSOR_REPEATS, read_heads=cfg.READ_HEADS, write_heads=cfg.WRITE_HEADS, read_qk_channels=None, read_v_channels=None, write_qk_channels=None, write_v_channels=None, mlp_expansion=4, mlp_activation='silu', write_context='conditioning_workspace', pos_freq=cfg.POS_FREQ, rope_base=10000.0, conditioning='left-padded digit/PAD vocabulary; all-PAD null; active unmasked PAD slots', workspace_position='1D RoPE on read Q, process Q/K, write K', coordinate_jitter=cfg.COORDINATE_JITTER, dropout=cfg.MLP_DROPOUT, attention_dropout=cfg.ATTENTION_DROPOUT, query_chunk_size=cfg.QUERY_CHUNK_SIZE, num_classes=cfg.NUM_CLASSES, token_count=cfg.TOKEN_COUNT, checkpointing=True)
    settings.update(model_settings or {})
    if settings.pop('local_features', cfg.LOCAL_FEATURES):
        settings['architecture'] = 'ripple_velocity_adaln_v3'
    if settings['num_heads'] is None:
        settings['num_heads'] = max(1, settings['d_channels'] // 64)
    for key in ('read_heads', 'write_heads'):
        if settings[key] is None:
            settings[key] = settings['num_heads']
    return dict(model=settings, image_size=cfg.IMAGE_SIZE, weight_order=['X', 'N', 'Y'], training=dict(image_sizes=[cfg.IMAGE_SIZE], objective='Direct-path velocity MSE: X-(b*N+c*Y)/(b+c), one pass', gradient_loss_weight=cfg.GRADIENT_LOSS_WEIGHT, mixture_sampling='Continuous Dirichlet with sample-dependent edge projection', dirichlet_concentration=cfg.DIRICHLET_CONCENTRATION, edge_projection_probability='(1 - dropped coefficient)^4 / 3 per edge', start_edge_corner_fraction=0.5, terminal_x_handling='excluded from sampled training weights', noise='torch.rand, pixel-space [0,1]', condition_dropout=cfg.CONDITION_DROPOUT, ema_decay=cfg.EMA_DECAY, geometry='Enclosing-square Fourier coordinates; fresh per-image cell jitter shared by encoder, decoder and CFG branches', attention=f"{settings['block_count']} distinct preprocess/read/postprocess/write sets with independent parameters; stack repeated {settings['processor_repeats']} times; persistent pixel and text/PAD states; one RGB velocity head"), sampling=dict(num_steps=cfg.SAMPLE_STEPS, step_size=cfg.SAMPLE_STEP_SIZE, schedule=cfg.SAMPLE_SCHEDULE, cfg_scale=cfg.CFG_SCALE, mode='diffusion'))


def save_checkpoint(model, conditioner, folder, epoch, config, *, cfg=DEFAULT_CONFIG, training_state=None):
    folder.mkdir(parents=True, exist_ok=True)
    prefix = f'{cfg.DATASET_NAME}_E{epoch:04d}'
    config_name = f'{prefix}_config.json'
    if (folder / config_name).exists():
        raise FileExistsError(f'Checkpoint already exists: {folder / config_name}')
    with TemporaryDirectory(dir=folder) as staging:
        staging = Path(staging)
        names = []
        for suffix, module in (('rift', model), ('conditioner', conditioner)):
            name = f'{prefix}_{suffix}.safetensors'
            save_file({key: value.detach().cpu().contiguous() for key, value in module.state_dict().items()}, str(staging / name))
            names.append(name)
        if training_state is not None:
            name = f'{cfg.DATASET_NAME}_training_state.pt'
            torch.save(training_state, staging / name)
            names.append(name)
        (staging / config_name).write_text(json.dumps(config, indent=2))
        # Publish metadata last so a partial checkpoint does not qualify for resume.
        for name in (*names, config_name):
            (staging / name).replace(folder / name)


def latest_training_checkpoint(folder, dataset_name):
    prefix = f'{dataset_name}_E'
    candidates = []
    for path in folder.glob(f'{prefix}*_rift.safetensors'):
        epoch = path.name.removeprefix(prefix).removesuffix('_rift.safetensors')
        if epoch.isdigit() and all(infer_sidecar_path(path, suffix).is_file()
                                   for suffix in ('config.json', 'conditioner.safetensors')):
            candidates.append((int(epoch), path))
    return max(candidates, default=(0, None))


def read_training_history(path):
    return json.loads(path.read_text()) if path.is_file() else []


def save_loss_plot(history, folder, *, cfg=DEFAULT_CONFIG):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure = Figure(figsize=(9, 5))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot([row['epoch'] for row in history], [row['train_loss'] for row in history], label='Training')
    axis.plot([row['epoch'] for row in history], [row['validation_loss'] for row in history], label='EMA validation')
    axis.set(xlabel='Epoch', ylabel='Velocity loss', title=f'{cfg.IMAGE_SIZE}px pixel-space velocity training')
    axis.legend()
    axis.grid(alpha=0.2)
    figure.savefig(folder / 'losses.png', dpi=140, bbox_inches='tight')


def plot_step_losses(records, validation, folder, figure=None, show=True):
    """Show an ordinary blocking plot; preserve PNG and exact step values too."""
    import matplotlib.pyplot as plt
    import numpy as np
    if figure is None or not plt.fignum_exists(figure.number):
        figure, _ = plt.subplots(2, 2, figsize=(12, 8))
    total_axis, head_axis, horizontal_axis, vertical_axis = figure.axes
    for axis in figure.axes:
        axis.clear()
        axis.set_xlabel('Optimizer step')
        axis.grid(alpha=0.2)
    total_axis.set_ylabel('Velocity loss')
    head_axis.set_ylabel('Velocity MSE')
    values = np.array([[row[key] for key in ('step', 'loss', 'R', 'G', 'B')] for row in records])
    steps, losses = (values[:, 0], values[:, 1:])
    window = min(100, len(records))
    average = lambda column: np.convolve(column, np.ones(window) / window, mode='valid')
    total_axis.plot(steps, losses[:, 0], alpha=0.2, color='tab:blue', label='Training / batch')
    total_axis.plot(steps[window - 1:], average(losses[:, 0]), label=f'Training / {window}-step mean')
    if validation:
        total_axis.plot([row['step'] for row in validation], [row['validation_loss'] for row in validation], 'o--', label='EMA validation')
    for index, (channel, color) in enumerate(zip('RGB', ('tab:red', 'tab:green', 'tab:blue')), 1):
        head_axis.plot(steps[window - 1:], average(losses[:, index]), color=color, label=channel)
    total_axis.set_title('Total velocity loss')
    head_axis.set_title(f'Velocity channels / {window}-step mean')
    for axis, key, title in ((horizontal_axis, 'horizontal_loss', 'Horizontal loss'),
                             (vertical_axis, 'vertical_loss', 'Vertical loss')):
        axis.set(title=title, ylabel='Raw gradient MSE')
        samples = [(row['step'], row[key]) for row in records if key in row]
        if samples:
            gradient_steps, raw = np.array(samples).T
            gradient_window = min(100, len(samples))
            smoothed = np.convolve(raw, np.ones(gradient_window) / gradient_window, mode='valid')
            axis.plot(gradient_steps, raw, color='tab:blue', alpha=.2, label='Training / batch')
            axis.plot(gradient_steps[gradient_window - 1:], smoothed, color='tab:blue',
                      label=f'Training / {gradient_window}-step mean')
        else:
            axis.text(.5, .5, 'No recorded gradient losses', transform=axis.transAxes, ha='center')
    for axis in figure.axes:
        if axis.lines:
            axis.legend()
    figure.suptitle(f'RIPPLE training — optimizer step {int(steps[-1]):,}')
    figure.tight_layout()
    figure.savefig(folder / 'step_losses.png', dpi=140)
    (folder / 'step_losses.json').write_text(json.dumps(records))
    if show:
        plt.show()
    return figure


@torch.no_grad()
def evaluate(model, conditioner, loader, device, max_batches, use_bf16, *, cfg=DEFAULT_CONFIG):
    model.eval()
    conditioner.eval()
    generator_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if device.type == 'cuda' else None
    torch.manual_seed(1234)
    total, count = (0.0, 0)
    try:
        for index, (image, labels) in enumerate(loader):
            if index >= max_batches:
                break
            image, labels = (resize_image(image.to(device), cfg.IMAGE_SIZE), labels.to(device))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = prediction_loss(model, conditioner, image, labels, condition_dropout=0.0, cfg=cfg)
            total += float(loss) * len(image)
            count += len(image)
    finally:
        torch.random.set_rng_state(generator_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    return total / max(1, count)


@torch.no_grad()
def render_samples(model, conditioner, initial, device, folder, epoch, use_bf16, show=False, *, cfg=DEFAULT_CONFIG):
    import matplotlib.pyplot as plt
    labels = torch.tensor(cfg.CLASS_IDS, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        result = run_triangle_sampling(model, initial, conditioner(labels), conditioner(torch.full_like(labels, conditioner.num_classes)), num_steps=cfg.SAMPLE_STEPS, cfg_scale=cfg.CFG_SCALE, step_size=cfg.SAMPLE_STEP_SIZE, schedule=cfg.SAMPLE_SCHEDULE, mode='diffusion')
    figure, axes = plt.subplots(1, len(labels), figsize=(16, 2.3), squeeze=False)
    for label, axis, image in zip(labels, axes[0], result.samples):
        axis.imshow(image.float().cpu().permute(1, 2, 0).clamp(0, 1).numpy())
        axis.set_title(str(int(label)))
        axis.axis('off')
    figure.suptitle(f'EMA RIPPLE velocity | {initial.shape[-1]}px | epoch {epoch}')
    figure.savefig(folder / f'samples_{epoch:04d}.png', dpi=140, bbox_inches='tight')
    if show:
        plt.show()
        return figure
    plt.close(figure)


def render_triangle_loss_maps(model, conditioner, cases, device, folder, step, use_bf16, args, *, cfg=DEFAULT_CONFIG):
    import matplotlib.pyplot as plt
    print(f'EMA triangle velocity-loss sweep at step {step:,}: {len(cases)} fixed triplets', flush=True)
    results = evaluate_triangle_losses(model, conditioner, cases, device, divisions=args.triangle_loss_divisions, batch_size=args.triangle_loss_batch_size, use_bf16=use_bf16)
    figure = save_triangle_losses(results, folder, f'triangle_losses_step_{step:07d}', title=f'EMA velocity loss — optimizer step {step:,}', split_rgb=args.triangle_loss_rgb)
    try:
        if args.show_plots:
            plt.show()
    finally:
        plt.close(figure)


def main(argv=None, *, cfg=DEFAULT_CONFIG):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=cfg.EPOCHS, help='Total target epoch, including completed epochs')
    parser.add_argument('--batch-size', type=int, help='Override the saved batch size when resuming')
    parser.add_argument('--lr', type=float, help='Override the saved learning rate when resuming')
    parser.add_argument('--workers', type=int, default=cfg.NUM_WORKERS)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--precision', choices=['auto', 'fp32', 'bf16'], default='auto')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--max-train-batches', type=int)
    parser.add_argument('--validation-batches', type=int, default=25)
    parser.add_argument('--checkpointing', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--width', type=int, default=cfg.D_CHANNELS)
    parser.add_argument('--heads', type=int, default=cfg.NUM_HEADS)
    parser.add_argument('--blocks', type=int, default=cfg.BLOCK_COUNT)
    parser.add_argument('--processor-repeats', type=int, default=cfg.PROCESSOR_REPEATS)
    parser.add_argument('--read-heads', type=int, default=cfg.READ_HEADS)
    parser.add_argument('--write-heads', type=int, default=cfg.WRITE_HEADS)
    parser.add_argument('--read-qk-channels', type=int)
    parser.add_argument('--read-v-channels', type=int)
    parser.add_argument('--write-qk-channels', type=int)
    parser.add_argument('--write-v-channels', type=int)
    parser.add_argument('--token-count', type=int, default=cfg.TOKEN_COUNT, help='Total active conditioning/workspace slots, including left padding')
    parser.add_argument('--coordinate-jitter', type=float, default=cfg.COORDINATE_JITTER)
    parser.add_argument('--dropout', type=float, default=cfg.MLP_DROPOUT)
    parser.add_argument('--attention-dropout', type=float, default=cfg.ATTENTION_DROPOUT)
    parser.add_argument('--query-chunk-size', type=int, default=cfg.QUERY_CHUNK_SIZE)
    parser.add_argument('--plot-every', type=int, default=cfg.PLOT_EVERY, help='Refresh live losses every N optimizer steps')
    parser.add_argument('--show-plots', action=argparse.BooleanOptionalAction, default=cfg.SHOW_PLOTS)
    parser.add_argument('--triangle-loss-every', type=int, default=cfg.TRIANGLE_LOSS_EVERY, help='EMA velocity-loss triangle sweep interval; 0 disables')
    parser.add_argument('--triangle-loss-divisions', type=int, default=cfg.TRIANGLE_LOSS_DIVISIONS, help='Subdivisions per side of the loss triangle')
    parser.add_argument('--triangle-loss-batch-size', type=int, default=cfg.TRIANGLE_LOSS_BATCH_SIZE)
    parser.add_argument('--triangle-loss-rgb', action=argparse.BooleanOptionalAction, default=cfg.TRIANGLE_LOSS_SPLIT_RGB)
    parser.add_argument('--output', type=Path, default=cfg.MODEL_DIR)
    parser.add_argument('--resume-training', action=argparse.BooleanOptionalAction, default=cfg.RESUME_TRAINING)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(args.output / '.training.lock', timeout=0):
            train_in_folder(args, cfg, parser)
    except Timeout:
        parser.error(f'Another trainer is using {args.output}. Close it or choose a fresh --output directory')


def train_in_folder(args, cfg, parser):
    completed_epoch, resume_path = latest_training_checkpoint(args.output, cfg.DATASET_NAME)
    if not args.resume_training and list(args.output.glob(f'{cfg.DATASET_NAME}_E*_rift.safetensors')):
        parser.error('Output already contains checkpoints. Enable resume or choose a fresh --output directory')
    previous = load_checkpoint_config(resume_path) if resume_path else {}
    previous_training = previous.get('training', {})
    if args.epochs <= completed_epoch:
        print(f'{resume_path.name} already reached epoch {completed_epoch}. Set --epochs above {completed_epoch} to continue.')
        return
    restore_rng = args.seed is None
    args.seed = previous_training.get('seed', 0) if restore_rng else args.seed
    args.lr = previous_training.get('lr', cfg.LR) if args.lr is None else args.lr
    args.batch_size = previous_training.get('batch_size', cfg.BATCH_SIZE) if args.batch_size is None else args.batch_size
    if resume_path:
        if previous.get('dataset', cfg.DATASET_NAME) != cfg.DATASET_NAME:
            parser.error(f'Checkpoint dataset does not match {cfg.DATASET_NAME}')
        cfg = replace(cfg, IMAGE_SIZE=previous['image_size'], IMAGE_CHANNELS=previous['model']['image_channels'])
    if args.triangle_loss_every < 0 or args.triangle_loss_batch_size < 1:
        parser.error('Triangle loss interval must be nonnegative and batch size positive')
    if args.triangle_loss_divisions < 2:
        parser.error('Triangle mesh divisions must be at least 2')
    args.heads = max(1, args.width // 64) if args.heads is None else args.heads
    args.read_heads = args.heads if args.read_heads is None else args.read_heads
    args.write_heads = args.heads if args.write_heads is None else args.write_heads
    if min(args.epochs, args.batch_size, args.validation_batches, args.plot_every) < 1 or args.lr <= 0 or args.workers < 0:
        parser.error('Epochs, batch size, lr, validation batches and plot interval must be positive; workers nonnegative')
    if args.max_train_batches is not None and args.max_train_batches < 1:
        parser.error('max-train-batches must be positive')
    if min(args.width, args.heads, args.blocks, args.token_count, args.processor_repeats, args.read_heads, args.write_heads, args.query_chunk_size) < 1 or args.width % args.heads:
        parser.error('Positive model dimensions/counts and width divisible by heads are required')
    if not 0 <= args.coordinate_jitter <= 1:
        parser.error('Jitter must be in [0,1]')
    if any((not 0 <= value < 1 for value in (args.dropout, args.attention_dropout))):
        parser.error('Dropout probabilities must be in [0,1)')
    import matplotlib
    if not args.show_plots:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.ioff()
    device = torch.device(args.device)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    bf16_supported = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    use_bf16 = bf16_supported if args.precision == 'auto' else args.precision == 'bf16'
    if use_bf16 and (not bf16_supported):
        parser.error('bf16 requires a supported CUDA GPU')
    model_settings = dict(d_channels=args.width, num_heads=args.heads, block_count=args.blocks, processor_repeats=args.processor_repeats, read_heads=args.read_heads, write_heads=args.write_heads, read_qk_channels=args.read_qk_channels, read_v_channels=args.read_v_channels, write_qk_channels=args.write_qk_channels, write_v_channels=args.write_v_channels, token_count=args.token_count, coefficient_frequencies=cfg.COEFFICIENT_FREQUENCIES, coordinate_jitter=args.coordinate_jitter, checkpointing=args.checkpointing, dropout=args.dropout, attention_dropout=args.attention_dropout, query_chunk_size=args.query_chunk_size)
    model_settings['local_features'] = cfg.LOCAL_FEATURES
    train_dataset = CharacterImages(cfg.DATASET_NAME, True, cfg.DATA_ROOT, cfg.IMAGE_CHANNELS)
    val_dataset = CharacterImages(cfg.DATASET_NAME, False, cfg.DATA_ROOT, cfg.IMAGE_CHANNELS)
    cfg = replace(cfg, NUM_CLASSES=train_dataset.num_classes)
    config = checkpoint_config(model_settings, cfg=cfg)
    if resume_path:
        if previous['model']['num_classes'] != train_dataset.num_classes or (
                'class_names' in previous and previous['class_names'] != train_dataset.class_names):
            parser.error('Checkpoint class vocabulary does not match the training dataset')
        config['model'] = previous['model']
    model, conditioner, _ = build_model_from_config(config, device)
    if resume_path:
        model.load_state_dict(load_file(str(resume_path)))
        vocabulary = infer_sidecar_path(resume_path, 'conditioner.safetensors')
        conditioner.load_state_dict(load_file(str(vocabulary)))
    ema_model, ema_conditioner = (copy.deepcopy(model).eval().requires_grad_(False), copy.deepcopy(conditioner).eval().requires_grad_(False))
    optimizer = torch.optim.AdamW([*model.parameters(), *conditioner.parameters()], lr=args.lr, weight_decay=0.0)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=device.type == 'cuda', persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_dataset, batch_size=cfg.EVAL_BATCH_SIZE, num_workers=args.workers)
    triangle_cases = fixed_character_cases(val_dataset, cfg.TRIANGLE_LOSS_PAIRS, cfg.IMAGE_SIZE, cfg.TRIANGLE_LOSS_SEED) if args.triangle_loss_every else []
    config['dataset'] = cfg.DATASET_NAME
    config['class_names'] = train_dataset.class_names
    config['training']['split'] = train_dataset.split_description
    config['training'].update(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, plot_every=args.plot_every, show_plots=args.show_plots, precision='bf16' if use_bf16 else 'fp32', started_utc=previous_training.get('started_utc', datetime.now(timezone.utc).isoformat()))
    config['training']['triangle_diagnostics'] = dict(every=args.triangle_loss_every, divisions=args.triangle_loss_divisions, batch_size=args.triangle_loss_batch_size, pairs=cfg.TRIANGLE_LOSS_PAIRS, seed=cfg.TRIANGLE_LOSS_SEED, split_rgb=args.triangle_loss_rgb, color_limits=[1e-06, 1.0], weights='evenly spaced simplex probes, excluding terminal X')
    history, step_history = [], []
    global_step = 0
    if resume_path:
        state_path = args.output / f'{cfg.DATASET_NAME}_training_state.pt'
        state = torch.load(state_path, map_location='cpu', weights_only=True) if state_path.is_file() else None
        if state is not None and state['epoch'] == completed_epoch:
            model.load_state_dict(state['model'])
            conditioner.load_state_dict(state['conditioner'])
            optimizer.load_state_dict(state['optimizer'])
            for group in optimizer.param_groups:
                group['lr'] = args.lr
            history, step_history = state['history'], state['step_history']
            global_step = state['step']
            if restore_rng:
                random.setstate(state['python_rng'])
                torch.random.set_rng_state(state['torch_rng'])
                if device.type == 'cuda' and len(state['cuda_rng']) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all(state['cuda_rng'])
            print(f'Resuming epoch {completed_epoch + 1} from {resume_path.name} with saved optimizer state.')
        else:
            history = [row for row in read_training_history(args.output / 'history.json') if row['epoch'] <= completed_epoch]
            last_step = history[-1]['step'] if history and history[-1]['epoch'] == completed_epoch else 0
            global_step = previous_training.get('completed_steps', last_step)
            if not global_step:
                saved_batch_size = previous_training.get('batch_size', cfg.BATCH_SIZE)
                global_step = completed_epoch * ((len(train_dataset) + saved_batch_size - 1) // saved_batch_size)
                print(f'Checkpoint has no step count. Estimated {global_step:,} completed steps from the dataset and saved batch size.')
            step_history = [row for row in read_training_history(args.output / 'step_losses.json') if row['step'] <= global_step]
            print(f'Resuming epoch {completed_epoch + 1} from {resume_path.name} using EMA weights and a fresh optimizer.')
        del state
        config['training']['resumed_from'] = resume_path.name
        config['training']['completed_epochs'] = completed_epoch
        config['training']['completed_steps'] = global_step
    (args.output / 'run_config.json').write_text(json.dumps(config, indent=2))
    initial = torch.rand((len(cfg.CLASS_IDS), cfg.IMAGE_CHANNELS, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE), device=device, generator=torch.Generator(device=device).manual_seed(args.seed + 1))
    print(f'{cfg.DATASET_NAME} RIPPLE velocity, training only at {cfg.IMAGE_SIZE}px. Parameters: {sum((p.numel() for p in model.parameters())):,}')
    print(f'{model.token_count} active text/PAD slots (RoPE); {model.block_count} preprocess/read/postprocess/write sets × {model.processor_repeats} repeats; independent stages; gated AdaLN throughout; width={model.d_channels}; jitter={model.coordinate_jitter}')
    print(f'Outputs: {args.output.resolve()}; EMA={cfg.EMA_DECAY}; one tanh velocity head; explicit ABC conditioning')
    loss_figure, sample_figure = (None, None)
    for epoch in range(completed_epoch + 1, args.epochs + 1):
        model.train()
        conditioner.train()
        total, count = (0.0, 0)
        for index, (image, labels) in enumerate(tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}')):
            if args.max_train_batches is not None and index >= args.max_train_batches:
                break
            image, labels = (resize_image(image.to(device), cfg.IMAGE_SIZE), labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss, components = prediction_loss(model, conditioner, image, labels,
                                                   condition_dropout=cfg.CONDITION_DROPOUT, return_gradients=True, cfg=cfg)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Non-finite velocity loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*model.parameters(), *conditioner.parameters()], 1.0, error_if_nonfinite=True)
            optimizer.step()
            update_ema(model, ema_model, cfg.EMA_DECAY)
            update_ema(conditioner, ema_conditioner, cfg.EMA_DECAY)
            global_step += 1
            loss_value, r_loss, g_loss, b_loss, horizontal, vertical = (
                torch.cat((loss.detach().view(1), components)).float().cpu().tolist()
            )
            step_history.append(dict(step=global_step, loss=loss_value, R=r_loss, G=g_loss, B=b_loss,
                                     horizontal_loss=horizontal, vertical_loss=vertical))
            total += loss_value * len(image)
            count += len(image)
            if global_step % args.plot_every == 0:
                loss_figure = plot_step_losses(step_history, history, args.output, loss_figure, args.show_plots)
            if args.triangle_loss_every and global_step % args.triangle_loss_every == 0:
                render_triangle_loss_maps(ema_model, ema_conditioner, triangle_cases, device, args.output, global_step, use_bf16, args, cfg=cfg)
        validation = evaluate(ema_model, ema_conditioner, val_loader, device, args.validation_batches, use_bf16, cfg=cfg)
        history.append(dict(epoch=epoch, step=global_step, train_loss=total / max(1, count), validation_loss=validation))
        config['training']['completed_epochs'] = epoch
        config['training']['completed_steps'] = global_step
        training_state = dict(epoch=epoch, step=global_step, model=model.state_dict(),
                              conditioner=conditioner.state_dict(), optimizer=optimizer.state_dict(),
                              history=history, step_history=step_history, python_rng=random.getstate(),
                              torch_rng=torch.random.get_rng_state(),
                              cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
        save_checkpoint(ema_model, ema_conditioner, args.output, epoch, config, cfg=cfg, training_state=training_state)
        (args.output / 'history.json').write_text(json.dumps(history, indent=2))
        save_loss_plot(history, args.output, cfg=cfg)
        if sample_figure is not None:
            plt.close(sample_figure)
        sample_figure = render_samples(ema_model, ema_conditioner, initial, device, args.output, epoch, use_bf16, show=args.show_plots, cfg=cfg)
        print(history[-1], flush=True)
    if step_history:
        loss_figure = plot_step_losses(step_history, history, args.output, loss_figure, args.show_plots)
        if args.triangle_loss_every and global_step % args.triangle_loss_every:
            render_triangle_loss_maps(ema_model, ema_conditioner, triangle_cases, device, args.output, global_step, use_bf16, args, cfg=cfg)
