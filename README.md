# RIPPLE

![RIPPLE Banner](ripple_banner.png)

**Resolution Invariant Pixel Processing through Latent Exchange**

RIPPLE explores **resolution-invariant image generation**: the goal is to train
one model at a given resolution, then use the same weights to generate at lower
or higher resolutions and unfamiliar aspect ratios. Pixels are positioned using
continuous coordinates measured relative to the image's enclosing square. This
gives the model a shared spatial frame across image sizes while retaining
aspect-ratio information. Fourier features and training-time coordinate jitter
encourage learning across that continuous frame. Changing resolution means
evaluating the model at a different grid of coordinates; how well image quality
generalizes is what the experiments measure.

**Native in-place editing** is part of the same formulation. Generation starts
from noise; editing starts from an existing image, optionally mixed with noise.
The model predicts per-pixel changes that progressively move the current image
toward the requested result. The aim is to retain useful source content while
changing what the conditioning asks for, with no required reset to pure noise.
Generation and editing use the same model, velocity head and sampling process.

To make pixel-space processing practical, each pixel keeps an evolving feature
vector and exchanges information through a small workspace of conditioning and
active padding tokens. This provides communication across the image without
full pixel-to-pixel attention, patch concatenation, or an autoencoder. Continuous
image coordinates and a compact attention workspace are the architectural basis
for the resolution and aspect-ratio experiments.

The current MNIST and Omniglot experiments share the same architecture and
training/inspection/gallery workflows. The model predicts a single RGB
**velocity**, conditioned on the known mixture coefficients `a(X), b(N), c(Y)`
for target image, noise and source image. The sampler tracks these coefficients
throughout generation or editing.

## Architecture

The running tensors are image features `[B, H*W, D]` and a conditioning workspace
`[B, T, D]`. Training defaults are `D=512` and `T=10`. There are six distinct
blocks, with one whole-stack repetition by default. Every block does:

```text
preprocess -> read -> postprocess -> write
```

All four stages have **independent attention, MLP, normalization and AdaLN
projection parameters**, both within each block and across different blocks.
Pixel and workspace states persist through the entire forward pass.

```mermaid
flowchart TD
    I[RGB + continuous coordinate features] --> P[Persistent pixel features]
    C[Active left-PAD tokens + digit] --> W[Persistent conditioning workspace]
    A[a X, b N, c Y] --> E[Fourier features + MLP: one coefficient embedding]
    W --> S1[Preprocess: workspace bidirectional attention + MLP]
    E --> S1
    S1 --> R[Read: workspace queries image + MLP]
    P --> R
    E --> R
    R --> S2[Postprocess: independent bidirectional attention + MLP]
    E --> S2
    S2 --> WR[Write: image queries workspace + MLP]
    P --> WR
    E --> WR
    WR --> NEXT[Carry updated pixels and workspace into the next block]
    NEXT --> OUT[After all blocks: pixel LayerNorm + linear RGB projection]
    OUT --> V[Velocity = tanh of raw output]
```

### Pixels and continuous coordinates

Each RGB pixel is concatenated with sine/cosine Fourier features of its `(x,y)`
position, then projected once to width `D`. Six frequencies per axis give
24 coordinate features: 27 inputs including RGB. The original RIFT coordinate
convention uses the enclosing square as a common distance unit:

```text
x = (column + 0.5 - width/2) / max(height, width)
y = (row    + 0.5 - height/2) / max(height, width)
frequencies = [1, 2, 4, 8, 16, 32]
coordinate features = sin and cos of 2*pi*frequency*coordinate
```

This preserves aspect-ratio information. Training adds fresh independent uniform
jitter within each pixel cell. Positions are constructed once per forward and
shared across blocks and CFG branches. Inference uses pixel centers.

There is no required image-size divisor or minimum of 64 pixels. Positive
rectangular sizes, including odd dimensions, are accepted. Aspect-ratio tests
round only to integer pixel dimensions, near the requested total pixel budget.
Unseen-resolution quality is an experimental result, not a guarantee of the
coordinate system.

### Conditioning tokens are the workspace

The vocabulary contains one embedding per dataset class and one trainable PAD
embedding. MNIST has ten digit classes; Omniglot class IDs are discovered from
the dataset and recorded with their character names in the checkpoint. For MNIST,
the current ten-slot training default is:

```text
digit 5: [PAD, PAD, ..., PAD, 5]     # Nine PADs + digit
null:    [PAD, PAD, ..., PAD, PAD]   # Ten PADs
```

`--token-count 100` gives 99 left-PAD tokens plus the digit instead. Padding is
active working space: it is unmasked, trainable and not forced to zero. There
are no separate learned image-latent tokens or per-slot query vectors.

1D RoPE distinguishes workspace slots. It rotates workspace Q during read,
workspace Q/K during process, and workspace K during write. V stays unrotated.
Image tokens use their 2D coordinate features without 1D raster-index RoPE.
Identical PAD embeddings can therefore gather different image summaries.

Workspace embeddings restart at each model call, including each sampling step.
Updates persist within that forward pass only.

### Shared coefficient embedding and gated AdaLN

Coefficients always use **X/N/Y order** and sum to one. Raw coefficients and
sine/cosine features at six frequencies are passed through one SiLU MLP to
create a `D`-wide vector. Including raw coefficients preserves endpoint identity.
This embedding is computed once per model call and reused by every stage and
both CFG branches; it is not an evolving workspace token.

Each of preprocess, read, postprocess and write has **two independent projections** from that
base embedding: one produces attention modulation, the other MLP modulation.
Each projection outputs three `D`-wide vectors: scale `gamma`, shift `beta`, and
residual gate `alpha`. There are eight such projections per block; preprocess and postprocess have
independent pairs. All reuse the same original coefficient embedding.

```text
attention_input = LayerNorm(receiver) * (1 + gamma_attention) + beta_attention
receiver = receiver + alpha_attention * attention_update(attention_input, context)

mlp_input = LayerNorm(receiver) * (1 + gamma_mlp) + beta_mlp
receiver = receiver + alpha_mlp * MLP(mlp_input)
```

Recipient LayerNorm has no learned affine parameters; AdaLN supplies them. For
cross-attention, the source/context has its own ordinary LayerNorm before K/V
projection. Modulation is applied before recipient Q projection, not after the
stage where a later normalization would partly renormalize it. Preprocess and postprocess each use
their own modulated workspace input for Q, K and V.

Modulation output projections use **AdaLN-Zero** initialization: all scales,
shifts and residual gates initially output zero. Every stage starts as an
identity residual update; its gates learn to admit attention and MLP updates.

| Stage | Queries / receiver | Keys and values | MLP acts on |
|---|---|---|---|
| Preprocess | Workspace | Workspace | Workspace |
| Read | Workspace | Image features | Workspace |
| Postprocess | Workspace | Workspace | Workspace |
| Write | Image features | Workspace | Image features |

All MLPs have the same structure with independent parameters between stages:
`D -> 4*D -> SiLU -> dropout -> D -> dropout`. Attention also has an output
projection and dropout. MLP/attention-output dropout defaults to 0.1;
attention-weight dropout defaults to zero. All attention is bidirectional.

After all blocks, a per-pixel LayerNorm and **one** `D -> 3` projection produce:

```text
velocity = tanh(raw_velocity)
```

Each component is in `(-1,1)` before CFG. There are no new-model X/N/Y heads.
The residual pixel path preserves local information while the workspace carries
information between different pixels.

### Attention and memory

For `P=H*W` pixels and `T` workspace tokens, each block performs two `P*T`
cross-attention interactions and two `T*T` workspace self-attention interactions
per head, rather than `P*P` pixel self-attention. Preprocess and postprocess
are separate workspace transformer modules. AdaLN projections and the shared
coefficient MLP provide numeric conditioning throughout.

PyTorch scaled-dot-product attention uses an available backend, including
FlashAttention when supported. Write queries are chunked (4096 pixels by
default), reusing workspace K/V across chunks. Image K/V are refreshed every
read. Persistent image features still require `P*D` values, and per-pixel MLPs
still cost computation. Gradient checkpointing recomputes whole blocks during
backward.

## Training: direct-path velocity

Let X be the desired digit, Y a different-class source digit and N independent
uniform RGB noise. Coefficients refer to full-image mixtures:

```text
Z = a*X + b*N + c*Y
r = b / (b+c)
base = r*N + (1-r)*Y
velocity_target = X - base
```

For a fixed base, `Z=a*X+(1-a)*base`, so the target is the derivative with respect
to progress `a`. It is **not** `X-Z`. The N:Y ratio stays fixed along each direct
training path. Pure generation targets `X-N`; pure editing targets `X-Y`.
The terminal X vertex has no unique N:Y ratio. If a sampled point rounds to
`(a,b,c)=(1,0,0)`, move it one grid unit toward whichever of N/Y had the larger
unrounded coefficient. With 1000 divisions this is `(0.999,0.001,0)` or
`(0.999,0,0.001)`. Z, conditioning and the velocity target all use the adjusted
point. Every example remains in the batch and receives gradients. The mixture
helper retains a finite zero placeholder for explicit terminal-X diagnostic probes.

Training uses one model pass and velocity MSE. Every example draws ABC from
`Dirichlet(1,1,1)`, then rounds onto a coefficient simplex grid. With G grid
divisions, the spacing is 1/G and the integer counts sum to G. Floor the three
scaled coordinates, then allocate remaining units to their largest fractional
remainders. The current training configuration uses G=1000, or 0.001 spacing.
There is no independent edge/corner sampler or fixed edge fraction. Rounding
can naturally produce zero coordinates and exact vertices.

`COEFFICIENT_GRID_DIVISIONS` controls the grid. The **rounded** weights are
used both to construct Z and to condition the model, ensuring those inputs agree.
If a batch has no different-class source, its Y weight is folded into N. Explicit
weights supplied for controlled evaluation are not rounded. Inference scheduler
coordinates are also not rounded: AdaLN can receive intermediate values between
the training grid points.

Conditioning dropout replaces the digit with PAD in 10% of examples. Numeric
conditioning remains available. The image, full noise/source mixture and direct
velocity target are unchanged in form.

## Entry points and settings

Each dataset has three small configuration entry points. Their `CONFIG` objects
use shared workflows, so fixes and model changes apply to both datasets.

| Purpose | MNIST | Omniglot |
|---|---|---|
| Train and save EMA checkpoints | `MNIST/train.py` | `omniglot/train.py` |
| Inspect behavior, losses and intermediate outputs | `MNIST/inspection.py` | `omniglot/inspection.py` |
| Render final-image galleries and CFG comparisons | `MNIST/inference.py` | `omniglot/inference.py` |

The visual suite is named `inspection.py`. Files named `test_*.py` under `tests/`
are automated tests and never launch training or dataset downloads.

```bash
pip install -r requirements.txt
python MNIST/train.py
python MNIST/inspection.py
python MNIST/inference.py

python omniglot/train.py
python omniglot/inspection.py
python omniglot/inference.py
```

Configuration comments describe the setting's function and valid behavior,
independently of its selected value. For example, scheduler comments explain
both fixed linear progress and geometric phi progress. Additional shared defaults
are defined by `TrainingConfig`, `InspectionConfig` and `GalleryConfig` in their
respective workflow modules.

### Datasets and class IDs

Both datasets expose RGB tensors, class IDs and matching class vocabularies.
MNIST uses its official training/test examples. Omniglot uses the background
character set and holds out every fifth drawing within each character: 16
training and 4 held-out drawings from each of its 20-example classes. This keeps
conditioning class IDs the same during training and inspection. Class names and
drawing filenames are sorted so filesystem listing order does not change IDs or
held-out selections. The official
disjoint evaluation-character set is not used as a same-label validation set.
Native foreground/background polarity is preserved.

All class IDs are saved alongside the dataset's class names. `CLASS_IDS` selects
the subset shown by previews, inspection and inference. Omniglot defaults to ten
selected IDs for readable galleries while training on its full vocabulary.
Noncontiguous selections are supported; cyclic edits stay within the selected
class list. Downloaded data is cached under the root `data/` folder.

## Training and checkpoints

Training defaults are 28px RGB images, width 512, ten conditioning slots, six
independent blocks, one whole-stack repetition, batch size 32 and 20 epochs.
AdamW uses learning rate 1e-4 and gradient clipping at 1. Gradient checkpointing
is enabled. Supported CUDA devices use BF16 automatically; FP32 remains
available. Training dimensions, optimizer settings and plotting controls are
editable in each dataset's `train.py` configuration or through its command line:

```bash
python MNIST/train.py --width 256 --heads 4 --token-count 100
python omniglot/train.py --epochs 30 --batch-size 16
python MNIST/train.py --help
```

The model and vocabulary have frozen EMA copies, updated every optimizer step
with decay 0.999. EMA weights are used for validation, previews and checkpoints.
Resizing uses antialiased bicubic interpolation. Loss windows appear every 1000
optimizer steps, showing total and RGB-channel velocity errors; epoch sample
grids also appear. Displays use ordinary blocking `plt.show()`—close each window
to continue. `--no-show-plots` saves figures without opening windows.

The checkpoint folders are always:

```text
MNIST/models/ripple/
omniglot/models/ripple/
```

Architecture metadata identifies the current independent-stage model as
`ripple_velocity_adaln_v2`. File groups contain EMA model weights, vocabulary
weights and configuration. The established `_rift.safetensors` filename suffix
is retained as the current serialization convention:

```text
MNIST_E0001_rift.safetensors
MNIST_E0001_conditioner.safetensors
MNIST_E0001_config.json

Omniglot_E0001_rift.safetensors
Omniglot_E0001_conditioner.safetensors
Omniglot_E0001_config.json
```

Training refuses to overwrite a folder already containing matching checkpoints.
Existing data, models and experiment outputs are preserved by repository cleanup.
There is no old architecture, X/N/Y output-head or estimated-coefficient path.

## Final-image inference galleries

`inference.py` focuses on completed images rather than debugging traces. By
default it renders the ten configured classes at **14, 28, 64, 128 and 1024px**,
and a separate CFG grid with guidance values **0, 1, 2, 4 and 8** at 28px.

One master uniform noise field is created from `SEED`. Each resolution samples
that field with nearest-exact interpolation, preserving uniform noise values
instead of averaging them toward gray. Every class and every CFG value at a
particular resolution receives **identical starting pixels**. The gallery
includes a source-noise column so the comparison is visible.

Every image is generated with **device batch size one**, including all 1024px
outputs and every CFG-grid cell. Finished images are moved to CPU memory before
the next generation. This avoids holding a ten-image megapixel batch in VRAM.
CUDA mixed precision is selected by `PRECISION='auto'`; `fp32`, `bf16` and `fp16`
can also be selected explicitly where supported.

A single tqdm line tracks integration steps across the gallery. Its description
updates to the current resolution, class and CFG value; its postfix shows the
current image's step count. Timings are measured during the actual generation:

- Per-image wall time, including conditioning, sampling and image transfer.
- Inclusive model and block times, plus preprocess/read/postprocess/write totals.
- Image projection, ABC embedding, output normalization/readout and other model work.
- Peak allocated and reserved CUDA memory for each output.

CUDA module timings use event pairs and synchronize once after a profiled
forward sequence, rather than synchronizing every hook. CPU timings use a wall
clock. These are instrumented execution times, including first-call overhead;
model/block times include their children and must not be added to child-stage
totals. The recorded generation times exclude waiting for plot windows to close.

`SAVE_PROFILES=True` updates `timings.json` after each completed resolution or CFG row under
`<dataset>/media/inference/seed_<SEED>/`. `SAVE_IMAGES=True` additionally saves
gallery PNGs and native-resolution individual images. The configuration supports
changing class IDs, resolution lists, CFG rows, grid resolution and visibility.
The current sampler uses 20 linear steps of size 0.05; phi scheduling derives
progress from the remaining coefficient mass.

## Inspection suite

`inspection.py` examines what the model is doing:

- Square-resolution and rectangular/aspect-ratio generation, including odd sizes.
- Cyclic class edits at different source/noise mixtures, with same-class controls.
- Intermediate pixel states and conditional, null and guided velocity traces.
- Nominal coefficient triangles and histories throughout integration.
- Saved optimizer-step, RGB-channel and EMA validation loss curves.
- Fixed-triplet velocity-loss triangles at training-grid and intermediate ABC values.

Choose sections with `RUN_*` and `SHOW_*` fields in `InspectionConfig` or the
entry-point configuration. `SHOW_FIGURES` controls blocking plot windows;
`SAVE_FIGURES` exports figures and diagnostic data to
`<dataset>/media/inspection/`. `MODEL_PATH` selects an explicit checkpoint;
otherwise the newest matching checkpoint in `models/ripple/` is used.

### Velocity-loss triangles

Each diagnostic fixes held-out X/N/Y images and constructs a fresh
`Z=aX+bN+cY` at every probe. It compares the model's conditional velocity with
the true direct-path target, without CFG or rollouts. Paired maps show points on
the configured training coefficient grid and unrounded intermediate points.
Interior probes are mesh-cell centers; edge probes lie halfway between adjacent
training-grid values. Nearby rounded counterparts provide paired error statistics.

Maps show their X/N/Y images and use a fixed logarithmic color scale across
training snapshots. Dots mark real evaluations; colors interpolate between them.
Separate RGB maps are optional. Terminal X is excluded from paired statistics
because its finite diagnostic placeholder differs from an approaching velocity.
Absolute error near pure noise also reflects ambiguity about the exact desired
character instance, so nearby comparisons are more informative than interpreting
all high loss as a coefficient-generalization failure.

Training evaluates the same fixed held-out cases/noise on its EMA model every
1000 optimizer steps and at the final partial interval. PNGs and per-probe JSON
are saved as `triangle_losses_step_XXXXXXX.*` in the run folder. Sweeps preserve
RNG, module modes, weights and gradients and add batched inference time.

```bash
python MNIST/train.py --triangle-loss-every 1000 --triangle-loss-rgb
python omniglot/train.py --triangle-loss-batch-size 4
python MNIST/train.py --triangle-loss-every 0
```

`TRIANGLE_LOSS_DIVISIONS` must divide the checkpoint coefficient-grid resolution.
Choosing the full grid resolution evaluates all grid points and dense intermediate
probes; the default coarser mesh keeps routine diagnostic sweeps smaller.

## Sampling

Coefficients are externally tracked: a/b/c map to X/N/Y. Pure noise starts at
`(0,1,0)`; editing with noise fraction q starts at `(0,q,1-q)`. The direct path
advances a and reduces b/c proportionally, preserving the initial N:Y ratio:

```text
progress = min(step_size, b+c)       # linear: fixed coefficient advance
progress = (b+c)*(3-sqrt(5))/2       # phi: geometric reduction
velocity = null_velocity + cfg_scale*(conditional_velocity-null_velocity)
image = clamp(image + progress*velocity, 0, 1)
```

Both branches receive the same ABC values. Model predictions need not exactly
follow nominal scheduler coordinates. With exact velocities, 20 linear steps of
0.05 traverse a full path. Inference coefficients remain continuous regardless
of training-grid spacing. At a=1 there is no additional movement.

## Source map and automated tests

| File | Responsibility |
|---|---|
| `modules/ripple.py` | Shared independent-stage pixel/workspace model, coordinates, RoPE and AdaLN |
| `modules/character_data.py` | RGB datasets, stable class IDs and Omniglot drawing splits |
| `modules/training.py` | Training configuration, loss, EMA, validation, plots and checkpoints |
| `modules/inspection.py` | Behavior, editing, traces and saved-loss inspection |
| `modules/gallery.py` | Shared-noise final products, CFG grids and one-image generation |
| `modules/profiling.py` | CPU/GPU module timing hooks and aggregation |
| `modules/inference.py` | Current checkpoint construction and loading |
| `modules/conditioning.py` | Shared class/PAD vocabulary and left-padding |
| `modules/endpoint_diffusion.py` | Simplex rounding, mixtures, terminal adjustment and velocity targets |
| `modules/triangle_sampling.py` | Guided velocity integration, progress bars and traces |
| `modules/velocity_diagnostics.py` | On/off-grid velocity-error maps and numeric exports |
| `tests/test_*.py` | Automated dataset, model, sampler, gallery, profiling and plot checks |

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Pytest only discovers `tests/test_*.py`; inspection scripts are not tests. Tests
use local synthetic fixtures and small untrained models, never launching a
training job or downloading datasets. CUDA checks run when a GPU is available.

RIPPLE uses the root [MIT license](LICENSE).
