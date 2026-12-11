"""Fixed-triplet velocity loss and sampling density across ABC."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from modules.endpoint_diffusion import triangle_training_pair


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


def triangle_probes(divisions=20):
    """Evenly spaced simplex probes, excluding the undefined terminal X vertex."""
    if not isinstance(divisions, int) or divisions < 2:
        raise ValueError('divisions must be an integer of at least 2')
    return torch.tensor([(a / divisions, b / divisions, (divisions - a - b) / divisions)
                         for a in range(divisions) for b in range(divisions + 1 - a)])


@torch.inference_mode()
def evaluate_triangle_losses(model, conditioner, cases, device, *, divisions=20,
                             batch_size=8, use_bf16=False):
    """Raw conditional velocity MSE per RGB channel, with fixed X/N/Y and actual ABC.

    Preserve module modes and RNG. No CFG, rollouts, jitter, optimizer or gradient
    changes. At each ABC construct the true Z and direct-path velocity target.
    """
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    device = torch.device(device)
    weights = triangle_probes(divisions)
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
                results.append(dict(case=case, weights=weights, mse_rgb=torch.cat(losses)))
    finally:
        for module,mode in modes:
            module.training = mode
    return results


def triangle_xy(weights):
    a, _, c = weights.unbind(dim=-1)
    return torch.stack((c + .5 * a, math.sqrt(3) / 2 * a), dim=-1).numpy()


def draw_triangle(axis):
    vertices = triangle_xy(torch.eye(3))
    axis.plot(*vertices[[0, 1, 2, 0]].T, color='.5', linewidth=1)
    for label, vertex, offset in zip(('X', 'N', 'Y'), vertices, ((0, 8), (-18, -12), (18, -12))):
        axis.annotate(label, vertex, xytext=offset, textcoords='offset points', ha='center')
    axis.set(xlim=(-.15, 1.15), ylim=(-.15, 1.), aspect='equal')
    axis.axis('off')


def plot_sampling_density(weights):
    """Bin interior draws on an equilateral mesh and label the boundary masses."""
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    figure, axis = plt.subplots(figsize=(8, 6), layout='constrained')
    zeros = weights.eq(0)
    interior = ~zeros.any(1)
    vertices = triangle_xy(torch.eye(3))
    divisions = 20
    grid = [(a, b) for a in range(divisions + 1) for b in range(divisions + 1 - a)]
    indices = {point: index for index, point in enumerate(grid)}
    cells = []
    for a, b in grid:
        if a + b < divisions:
            cells.append((indices[a, b], indices[a + 1, b], indices[a, b + 1]))
        if a + b < divisions - 1:
            cells.append((indices[a + 1, b], indices[a + 1, b + 1], indices[a, b + 1]))
    abc = torch.tensor([(a, b, divisions - a - b) for a, b in grid], dtype=torch.float64) / divisions
    mesh = Triangulation(*triangle_xy(abc).T, triangles=cells)
    points = weights[interior].double()
    points = points / points.sum(dim=1, keepdim=True)
    bins = mesh.get_trifinder()(*triangle_xy(points).T)
    counts = torch.as_tensor(bins, dtype=torch.long).bincount(minlength=len(cells))
    heat = axis.tripcolor(mesh, facecolors=counts.numpy(), cmap='viridis', vmin=0,
                         vmax=max(1, int(counts.max())))
    figure.colorbar(heat, ax=axis, label='Interior draws per triangle', shrink=.8)
    draw_triangle(axis)

    for missing, offset in enumerate(((0, -20), (20, 8), (-20, 8))):
        mask = zeros[:, missing] & (zeros.sum(1) == 1)
        ends = vertices[[index for index in range(3) if index != missing]]
        axis.plot(*ends.T, color='tab:orange', linewidth=2.5)
        axis.annotate(f'{mask.float().mean():.1%}', ends.mean(0), xytext=offset,
                      textcoords='offset points', ha='center', color='saddlebrown')
    for index, (vertex, offset) in enumerate(zip(vertices, ((0, -15), (15, 6), (-15, 6)))):
        share = weights[:, index].eq(1).logical_and(zeros.sum(1) == 2).float().mean()
        axis.scatter(*vertex, s=24, color='tab:orange', zorder=4)
        axis.annotate(f'{share:.1%}', vertex, xytext=offset, textcoords='offset points', ha='center')
    axis.set_title(f'Current training sampler density ({len(weights):,} simulated draws)\n'
                   f'{interior.float().mean():.1%} interior · edge and corner labels show share of all draws')
    return figure


def plot_triangle_losses(results, title='Velocity loss across ABC', split_rgb=False, color_limits=(1e-6,1.)):
    """Fixed log scale for comparing loss maps across cases and checkpoints."""
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.colors import LogNorm
    if not results:
        raise ValueError('At least one diagnostic case is required')
    low, high = color_limits
    if not 0 < low < high:
        raise ValueError('Color limits must satisfy 0 < low < high')
    channels = list(enumerate(('R','G','B'))) if split_rgb else [(None,'RGB mean')]
    fig = plt.figure(figsize=(8, len(results)*(1.6+3.7*len(channels))), layout='constrained')
    outer = fig.add_gridspec(len(results),1)
    for row,result in enumerate(results):
        case = result['case']
        section = outer[row].subgridspec(1+len(channels),1,height_ratios=[.42]+[1]*len(channels))
        images = section[0,:].subgridspec(1,3)
        for index,(label,image) in enumerate((('X: target '+str(case.target_label),case.clean),('N: fixed noise',case.noise),('Y: source '+str(case.source_label),case.source))):
            axis = fig.add_subplot(images[0,index])
            axis.imshow(image.float().permute(1,2,0).squeeze(-1).numpy(),cmap='gray',vmin=0,vmax=1)
            axis.set_title(label,fontsize=9)
            axis.axis('off')
        positions = triangle_xy(result['weights'])
        mesh = mtri.Triangulation(*positions.T)
        for channel, (component, label) in enumerate(channels):
            axis = fig.add_subplot(section[channel + 1, 0])
            errors = result['mse_rgb'].mean(1) if component is None else result['mse_rgb'][:, component]
            heat = axis.tripcolor(mesh, errors.clamp_min(low).numpy(), shading='gouraud',
                                 norm=LogNorm(low, high), cmap='magma')
            axis.scatter(*positions.T, s=4, color='white', alpha=.65, zorder=4)
            draw_triangle(axis)
            axis.set_title(f'{label}: {len(positions)} probes')
            fig.colorbar(heat, ax=axis, label='Velocity MSE (log scale)', extend='both', shrink=.8, panchor=False)
    fig.suptitle(title + '\nDots mark evaluations. The terminal X vertex has no unique velocity target.', fontsize=10)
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
                                     mse_rgb=result['mse_rgb'].tolist()))
    (folder/f'{name}.json').write_text(json.dumps(payload))
    return fig
