"""Final-image character galleries with controlled noise, CFG grids and timings."""
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from modules.character_data import experiment_folder
from modules.inference import load_checkpoint, normalize_size
from modules.profiling import InferenceProfiler
from modules.triangle_sampling import run_triangle_sampling


@dataclass
class GalleryConfig:
    DATASET_NAME: str = 'MNIST'  # Dataset namespace used for checkpoint and output folders.
    MODEL_DIR: Path | None = None  # Folder containing model/config/vocabulary checkpoint groups.
    MODEL_PATH: Path | None = None  # Explicit checkpoint; None selects the newest in MODEL_DIR.
    OUTPUT_DIR: Path | None = None  # Folder containing gallery PNGs and timing measurements.
    DEVICE: str = 'cuda'  # Compute device; unavailable CUDA falls back to CPU.
    CLASS_IDS: tuple = tuple(range(10))  # Conditioning IDs shown as gallery columns.
    SIZES: tuple = (14,28,64,128,1024)  # Output pixel resolutions; tuples specify height and width.
    CFG_SCALE: float = 4.  # Conditional-minus-null velocity multiplier for resolution galleries.
    CFG_VALUES: tuple = (0.,1.,2.,4.,8.)  # Guidance multipliers shown as rows in the CFG comparison.
    CFG_GRID_SIZE: int = 28  # Pixel resolution used for the separate guidance comparison.
    SAMPLE_STEPS: int = 20  # Maximum velocity integration iterations for each output.
    STEP_SIZE: float = .05  # Progress in a per linear integration step.
    SCHEDULE: str = 'linear'  # linear: fixed progress; phi: geometric reduction of remaining mass.
    SEED: int = 0  # Local seed for the single master noise field reused by every comparison.
    PRECISION: str = 'auto'  # auto selects supported CUDA AMP; fp32 disables mixed precision.
    SHOW_IMAGES: bool = True  # Open completed galleries in ordinary blocking plot windows.
    SAVE_IMAGES: bool = False  # Export gallery figures and native-resolution individual images.
    SAVE_PROFILES: bool = True  # Export per-output timings and peak CUDA memory measurements.
    SHOW_PROGRESS: bool = True  # Display one progress line shared by all images and integration steps.

    def __post_init__(self):
        folder = experiment_folder(self.DATASET_NAME)
        if self.MODEL_DIR is None: self.MODEL_DIR = folder/'models'/'ripple'
        if self.OUTPUT_DIR is None: self.OUTPUT_DIR = folder/'media'/'inference'


def shared_noise(master, size):
    """Sample one fixed uniform field at the requested pixel centers.

    Nearest-exact sampling retains uniform noise values instead of averaging
    independent noise into a low-variance gray image. Each resolution reuses
    exactly these pixels across all class and guidance comparisons.
    """
    return F.interpolate(master,size=normalize_size(size),mode='nearest-exact').clone()


def precision_settings(device, precision):
    if precision not in {'auto','fp32','bf16','fp16'}:
        raise ValueError('precision must be auto, fp32, bf16 or fp16')
    if device.type != 'cuda':
        if precision not in {'auto','fp32'}:
            raise ValueError('Gallery mixed precision requires CUDA')
        return False,torch.float32
    if precision == 'fp32': return False,torch.float32
    with torch.cuda.device(device):
        bf16_supported = torch.cuda.is_bf16_supported()
    if precision == 'bf16' and not bf16_supported:
        raise ValueError('BF16 is unavailable on this CUDA device')
    dtype = torch.bfloat16 if precision=='bf16' or precision=='auto' and bf16_supported else torch.float16
    return True,dtype


@torch.inference_mode()
def generate_one(model, conditioner, noise, label, cfg_scale, device, settings, *, progress_bar=None):
    """Keep the device batch size at one, including megapixel outputs and CFG grids."""
    device = torch.device(device)
    amp,dtype = precision_settings(device,settings.PRECISION)
    if device.type=='cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    image = noise.to(device).clone()
    if image.shape[0] != 1:
        raise ValueError('Final-image generation expects a single source-noise image')
    labels = torch.tensor([label],device=device,dtype=torch.long)
    height,width = image.shape[-2:]
    def report_step(current, total):
        progress_bar.set_postfix(step=f'{current}/{total}', refresh=False)
        progress_bar.update(1)
    if progress_bar is not None:
        progress_bar.set_description(f'{settings.DATASET_NAME} {height}x{width} c{label} CFG{cfg_scale:g}', refresh=False)
        progress_bar.set_postfix(step=f'0/{settings.SAMPLE_STEPS}', refresh=False)
        progress_bar.refresh()
    with InferenceProfiler(model,device,conditioner) as profiler, torch.autocast(device.type,dtype=dtype,enabled=amp):
        positive,negative = conditioner(labels),conditioner(torch.full_like(labels,conditioner.num_classes))
        result = run_triangle_sampling(model,image,positive,negative,num_steps=settings.SAMPLE_STEPS,
            step_size=settings.STEP_SIZE,schedule=settings.SCHEDULE,mode='diffusion',cfg_scale=cfg_scale,
            progress=settings.SHOW_PROGRESS and progress_bar is None,
            progress_desc=f'{height}x{width} | class {label} | CFG {cfg_scale:g}',
            step_callback=report_step if progress_bar is not None else None)
    output = result.samples[0].float().cpu()
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    record = dict(label=int(label),cfg_scale=float(cfg_scale),height=height,width=width,
                  wall_seconds=perf_counter()-start,modules=profiler.timings,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None)
    return output,record


def print_profile(records, title):
    """Summarize inclusive model/block timings separately from individual stages."""
    total = sum(record['wall_seconds'] for record in records)
    peak = max((record['peak_allocated_bytes'] or 0 for record in records),default=0)
    memory = f'{peak/2**30:.2f} GiB' if any(record['peak_allocated_bytes'] is not None for record in records) else 'not measured (CPU)'
    tqdm.write(f'{title}: {len(records)} outputs, {total:.3f}s generation wall time, peak allocated VRAM {memory}')
    grouped = {}
    blocks = {}
    for record in records:
        for name,values in record['modules'].items():
            if name.startswith('block.'):
                target = blocks if len(name.split('.'))==2 else grouped
                key = name if target is blocks else name.split('.')[-1]
            else:
                target,key = grouped,name
            target[key] = target.get(key,0.)+values['seconds']
    tqdm.write('  Model/stages (inclusive seconds; model includes stages): '+', '.join(f'{key}={value:.3f}' for key,value in grouped.items()))
    tqdm.write('  Blocks (inclusive seconds): '+', '.join(f'{key}={value:.3f}' for key,value in blocks.items()))


def show_gallery(images, labels, row_labels, title, path, cfg, noise=None):
    import matplotlib.pyplot as plt
    rows,columns = len(images),len(labels)+(noise is not None)
    figure,axes = plt.subplots(rows,columns,figsize=(max(8,columns*1.7),max(2.7,rows*2.1)),squeeze=False)
    for row,outputs in enumerate(images):
        offset = int(noise is not None)
        if noise is not None:
            axes[row,0].imshow(noise[0].permute(1,2,0).numpy(),vmin=0,vmax=1)
            axes[row,0].set_title('Source noise')
        for column,(label,image) in enumerate(zip(labels,outputs),start=offset):
            axes[row,column].imshow(image.permute(1,2,0).clamp(0,1).numpy(),vmin=0,vmax=1)
            if row==0: axes[row,column].set_title(str(label))
        for axis in axes[row]:
            axis.set(xticks=[],yticks=[])
        axes[row,0].set_ylabel(row_labels[row])
    figure.suptitle(title)
    figure.tight_layout(rect=(0,0,1,.93))
    if cfg.SAVE_IMAGES:
        path.parent.mkdir(parents=True,exist_ok=True)
        figure.savefig(path,dpi=160)
    try:
        if cfg.SHOW_IMAGES:
            plt.show()
    finally:
        plt.close(figure)


def run_gallery(cfg):
    """Render the resolution study and a separate CFG grid from one master noise field."""
    device = torch.device(cfg.DEVICE if not cfg.DEVICE.startswith('cuda') or torch.cuda.is_available() else 'cpu')
    model,conditioner,metadata,path = load_checkpoint(cfg.MODEL_DIR,cfg.DATASET_NAME,device,cfg.MODEL_PATH)
    labels = tuple(int(value) for value in cfg.CLASS_IDS)
    if not labels or any(label<0 or label>=metadata['model']['num_classes'] for label in labels):
        raise ValueError('Gallery class IDs must belong to the checkpoint vocabulary')
    sizes = tuple(normalize_size(size) for size in cfg.SIZES)
    cfg_size = normalize_size(cfg.CFG_GRID_SIZE)
    if not sizes: raise ValueError('At least one gallery size is required')
    height = max(size[0] for size in (*sizes,cfg_size))
    width = max(size[1] for size in (*sizes,cfg_size))
    generator = torch.Generator().manual_seed(cfg.SEED)
    master = torch.rand(1,metadata['model']['image_channels'],height,width,generator=generator)
    records = []
    folder = cfg.OUTPUT_DIR/f'seed_{cfg.SEED}'
    def save_profiles():
        if cfg.SAVE_PROFILES:
            folder.mkdir(parents=True,exist_ok=True)
            (folder/'timings.json').write_text(json.dumps(dict(checkpoint=str(path),seed=cfg.SEED,
                noise_resampling='nearest-exact sampling of one uniform master field',
                timing_note='Module/block totals are inclusive; do not sum parents and children.',outputs=records),indent=2))
    print(f'Loaded {path}; all outputs share one source noise field; device batch size=1',flush=True)
    total = len(labels)*(len(sizes)+len(cfg.CFG_VALUES))
    with tqdm(total=total*cfg.SAMPLE_STEPS,desc=f'{cfg.DATASET_NAME} final images',
              disable=not cfg.SHOW_PROGRESS,unit='step',dynamic_ncols=True,position=0) as bar:
        for size in sizes:
            noise = shared_noise(master,size)
            images,part = [],[]
            for label in labels:
                output,record = generate_one(model,conditioner,noise,label,cfg.CFG_SCALE,device,cfg,progress_bar=bar)
                images.append(output)
                record['comparison']='resolution'
                records.append(record)
                part.append(record)
                if cfg.SAVE_IMAGES:
                    import matplotlib.pyplot as plt
                    folder.mkdir(parents=True,exist_ok=True)
                    plt.imsave(folder/f'{size[0]}x{size[1]}_class_{label}_cfg_{cfg.CFG_SCALE:g}.png',output.permute(1,2,0).numpy())
                bar.set_postfix(seconds=f"{record['wall_seconds']:.2f}")
            print_profile(part,f'{cfg.DATASET_NAME} {size[0]}x{size[1]}')
            save_profiles()
            show_gallery([images],labels,[f'CFG {cfg.CFG_SCALE:g}'],f'{cfg.DATASET_NAME} | {size[0]}x{size[1]} | shared noise',
                         folder/f'resolution_{size[0]}x{size[1]}.png',cfg,noise)
        noise = shared_noise(master,cfg_size)
        grid,part = [],[]
        for guidance in cfg.CFG_VALUES:
            row = []
            for label in labels:
                output,record = generate_one(model,conditioner,noise,label,guidance,device,cfg,progress_bar=bar)
                row.append(output)
                record['comparison']='cfg'
                records.append(record)
                part.append(record)
                bar.set_postfix(seconds=f"{record['wall_seconds']:.2f}")
            grid.append(row)
            save_profiles()
        if grid:
            print_profile(part,f'{cfg.DATASET_NAME} CFG grid')
            show_gallery(grid,labels,[f'CFG {value:g}' for value in cfg.CFG_VALUES],
                         f'{cfg.DATASET_NAME} | {cfg_size[0]}x{cfg_size[1]} | identical input noise in every cell',
                         folder/'cfg_grid.png',cfg,noise)
    save_profiles()
    return records
