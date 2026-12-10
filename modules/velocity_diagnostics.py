"""Fixed-triplet velocity loss across training-grid and intermediate ABC values."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from modules.endpoint_diffusion import quantize_simplex, triangle_training_pair


@dataclass
class VelocityCase:
    clean: torch.Tensor
    noise: torch.Tensor
    source: torch.Tensor
    target_label: int
    source_label: int
    target_index: int
    source_index: int
    seed: int


def fixed_character_cases(dataset, pairs=((5,7), (3,8)), size=28, seed=12345):
    """Choose held-out class examples and fixed noise without advancing training RNG."""
    cases = []
    for case_index,(target, source) in enumerate(pairs):
        case_seed = seed+case_index
        generator = torch.Generator().manual_seed(case_seed)
        indices = []
        images = []
        for label in (target, source):
            matches = (dataset.targets == label).nonzero().flatten()
            if not len(matches):
                raise ValueError(f'No held-out example for class {label}')
            index = int(matches[0])
            image = dataset[index][0]
            image = F.interpolate(image[None], size=(size,size), mode='bicubic',
                                  align_corners=False, antialias=True)[0].clamp(0,1)
            indices.append(index)
            images.append(image)
        noise = torch.rand(images[0].shape, generator=generator)
        cases.append(VelocityCase(images[0], noise, images[1], target, source, *indices, case_seed))
    return cases


def triangle_probes(divisions=20, training_divisions=100):
    """Coarse grid, cell centers and every training-edge midpoint, plus paired grid points.

    Interior probes use mesh-cell centers; edge probes lie halfway between
    neighboring training-grid values. Rounded counterparts allow paired comparisons.
    Each coefficient is actually evaluated; no diagnostic inputs are quantized.
    """
    if (not isinstance(divisions,int) or not isinstance(training_divisions,int) or
            min(divisions,training_divisions)<1 or training_divisions % divisions):
        raise ValueError('divisions must be a positive divisor of training_divisions')
    grid = torch.tensor([[a/divisions,b/divisions,(divisions-a-b)/divisions]
                         for a in range(divisions+1) for b in range(divisions+1-a)], dtype=torch.float64)
    index = {(a,b):i for i,(a,b) in enumerate((a,b) for a in range(divisions+1) for b in range(divisions+1-a))}
    cells = []
    for a in range(divisions):
        for b in range(divisions-a):
            cells.append([index[a,b], index[a+1,b], index[a,b+1]])
            if a+b < divisions-1:
                cells.append([index[a+1,b], index[a,b+1], index[a+1,b+1]])
    centers = grid[torch.tensor(cells)].mean(1)
    midpoint = (torch.arange(training_divisions,dtype=torch.float64)+.5)/training_divisions
    edges = []
    for zero_axis in range(3):
        points = torch.zeros(training_divisions,3,dtype=torch.float64)
        other = [axis for axis in range(3) if axis != zero_axis]
        points[:,other[0]], points[:,other[1]] = midpoint, 1-midpoint
        edges.append(points)
    intermediate = torch.cat((centers,*edges))
    scaled = intermediate*training_divisions
    # Match the float32 coefficients actually sent to the model, including
    # tie-breaking when edge midpoints round to a nearby training-grid point.
    intermediate = intermediate[(scaled-scaled.round()).abs().amax(1)>1e-8].float()
    rounded = quantize_simplex(intermediate, training_divisions)
    units = (torch.cat((grid,rounded))*training_divisions).round().long()
    unique, inverse = torch.unique(units,dim=0,return_inverse=True)
    on_count = len(unique)
    weights = torch.cat((unique.double()/training_divisions,intermediate)).float()
    on_grid = torch.arange(len(weights)) < on_count
    pairs = torch.stack((inverse[len(grid):], torch.arange(len(intermediate))+on_count),1)
    return weights, on_grid, pairs


@torch.inference_mode()
def evaluate_triangle_losses(model, conditioner, cases, device, *, divisions=20,
                             training_divisions=100, batch_size=8, use_bf16=False):
    """Raw conditional velocity MSE per RGB channel, with fixed X/N/Y and actual ABC.

    Preserve module modes and RNG. No CFG, rollouts, jitter, optimizer or gradient
    changes. At each ABC construct the true Z and direct-path velocity target.
    """
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    device = torch.device(device)
    weights, on_grid, pairs = triangle_probes(divisions,training_divisions)
    modes = [(module,module.training) for root in (model,conditioner) for module in root.modules()]
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    results = []
    try:
        model.eval()
        conditioner.eval()
        with torch.random.fork_rng(devices=cuda_devices):
            for case in cases:
                x,n,y = (image.to(device)[None] for image in (case.clean,case.noise,case.source))
                losses = []
                for chunk in weights.split(batch_size):
                    count = len(chunk)
                    batch = triangle_training_pair(x.expand(count,-1,-1,-1), y.expand(count,-1,-1,-1),
                                                   noise=n.expand(count,-1,-1,-1), weights=chunk.to(device))
                    labels = torch.full((count,),case.target_label,device=device,dtype=torch.long)
                    with torch.autocast(device.type,dtype=torch.bfloat16,enabled=use_bf16):
                        prediction = model(batch.image,conditioner(labels),coefficients=batch.weights)[0]
                    error = (prediction.float()-batch.velocity.float()).square().mean((2,3))
                    losses.append(error.cpu())
                rgb = torch.cat(losses)
                # Terminal X is excluded from training; its diagnostic placeholder is zero.
                valid_pairs = pairs[weights[pairs[:,0],0] < 1]
                results.append(dict(case=case,weights=weights,on_grid=on_grid,pairs=valid_pairs,mse_rgb=rgb))
    finally:
        for module,mode in modes:
            module.training = mode
    return results


def plot_triangle_losses(results, title='Velocity loss across ABC', split_rgb=False, color_limits=(1e-6,1.)):
    """Fixed log scale for on-grid/intermediate comparisons and successive checkpoints."""
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.colors import LogNorm
    if not results:
        raise ValueError('At least one diagnostic case is required')
    low, high = color_limits
    if not 0 < low < high:
        raise ValueError('Color limits must satisfy 0 < low < high')
    channels = list(enumerate(('R','G','B'))) if split_rgb else [(None,'RGB mean')]
    fig = plt.figure(figsize=(11,len(results)*(1.6+3.7*len(channels))),layout='constrained')
    outer = fig.add_gridspec(len(results),1)
    xy = lambda w: torch.stack((w[:,2]+.5*w[:,0],math.sqrt(3)/2*w[:,0]),1).numpy()
    for row,result in enumerate(results):
        case = result['case']
        section = outer[row].subgridspec(1+len(channels),2,height_ratios=[.42]+[1]*len(channels))
        images = section[0,:].subgridspec(1,3)
        for index,(label,image) in enumerate((('X: target '+str(case.target_label),case.clean),('N: fixed noise',case.noise),('Y: source '+str(case.source_label),case.source))):
            axis = fig.add_subplot(images[0,index])
            axis.imshow(image.float().permute(1,2,0).squeeze(-1).numpy(),cmap='gray',vmin=0,vmax=1)
            axis.set_title(label,fontsize=9)
            axis.axis('off')
        for channel,(component,label) in enumerate(channels):
            axes = []
            errors = result['mse_rgb'].mean(1) if component is None else result['mse_rgb'][:,component]
            pairs = result['pairs']
            grid_mean = float(errors[pairs[:,0]].mean())
            off_mean = float(errors[pairs[:,1]].mean())
            for column,on in enumerate((True,False)):
                axis = fig.add_subplot(section[channel+1,column])
                mask = result['on_grid'] == on
                positions = xy(result['weights'][mask])
                mesh = mtri.Triangulation(positions[:,0],positions[:,1])
                heat = axis.tripcolor(mesh,errors[mask].clamp_min(low).numpy(),shading='gouraud',
                                      norm=LogNorm(low,high),cmap='magma')
                axis.scatter(positions[:,0],positions[:,1],s=2,c='white',alpha=.25)
                axis.plot([.5,0,1,.5],[math.sqrt(3)/2,0,0,math.sqrt(3)/2],color='.5',lw=.7)
                for name,pos in (('X / a',(.5,math.sqrt(3)/2)),('N / b',(0,0)),('Y / c',(1,0))):
                    axis.annotate(name,pos,xytext=(0,6),textcoords='offset points',ha='center',fontsize=8)
                axis.set(xlim=(-.08,1.08),ylim=(-.06,.95),aspect='equal',
                         title=f'{label}: '+('training-grid probes' if on else 'intermediate probes')+f' ({int(mask.sum())})')
                axis.axis('off')
                axes.append(axis)
            fig.colorbar(heat,ax=axes,label='Velocity MSE (log scale)',extend='both',shrink=.8)
            axes[0].text(.5,-.10,f'Paired nearby grid MSE: {grid_mean:.4g}',transform=axes[0].transAxes,ha='center',fontsize=8)
            axes[1].text(.5,-.10,f'Intermediate MSE: {off_mean:.4g}; difference: {off_mean-grid_mean:+.3g}',
                         transform=axes[1].transAxes,ha='center',fontsize=8)
    fig.suptitle(title+'\nFixed held-out X/N/Y; true velocity targets, no CFG. Dots are evaluations; colors interpolate.\n'
                 'Terminal X is excluded from training and paired statistics; its diagnostic placeholder is zero.',fontsize=10)
    return fig


def save_triangle_losses(results, folder, name, *, title, split_rgb=False):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    fig = plot_triangle_losses(results,title,split_rgb)
    fig.savefig(folder/f'{name}.png',dpi=140)
    payload = dict(title=title,metric='Conditional velocity MSE per RGB channel',cases=[])
    for result in results:
        case = result['case']
        payload['cases'].append(dict(target_label=case.target_label,source_label=case.source_label,
                                     target_index=case.target_index,source_index=case.source_index,noise_seed=case.seed,
                                     image_size=list(case.clean.shape),weights=result['weights'].tolist(),
                                     on_training_grid=result['on_grid'].tolist(),paired_indices=result['pairs'].tolist(),
                                     mse_rgb=result['mse_rgb'].tolist()))
    (folder/f'{name}.json').write_text(json.dumps(payload))
    return fig
