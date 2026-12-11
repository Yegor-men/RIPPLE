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

MNIST and Omniglot share the same pixel/workspace blocks, local pixel features,
velocity head, mixture sampler, and loss formulation. Both predict an RGB
**velocity** conditioned on the supplied mixture coefficients `a(X), b(N), c(Y)`
for target image, noise, and source image. The sampler tracks those coefficients
throughout generation or editing.

| Training setting | MNIST | Omniglot |
|---|---|---|
| Image size | 28 × 28 | 105 × 105 |
| Learned blocks × stack passes | 2 × 3 | 6 × 1 |
| Gradient loss weight | 1.0 | 0.1 |
| Batch size | 32 | 16 |

## Architecture

The running tensors are image features `[B, H*W, D]` and a conditioning workspace
`[B, T, D]`. Both configurations use `D=512`, `T=10`, and eight attention
heads for workspace, read, and write attention. Every block does:

```text
preprocess -> read -> postprocess -> write
```

All four stages have **independent attention, MLP, normalization and AdaLN
projection parameters**, both within each block and across different blocks.
Pixel and workspace states persist through the entire forward pass. MNIST
reuses the same two sets of parameters across its three stack passes.

```mermaid
flowchart TD
    I[Local pixel features] --> P[Pixel projection with continuous coordinate features]
    C[Active left-PAD tokens + class] --> W[Persistent conditioning workspace]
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
    NEXT --> OUT[Pixel LayerNorm and velocity head]
    I -. Raw-feature skip .-> OUT
    OUT --> V[Velocity = tanh of raw output]
```

### Pixels and continuous coordinates

Each pixel's input features are concatenated with sine/cosine Fourier features
of its `(x,y)` position, then projected to width `D`. Six frequencies per axis
give 24 position features, for a total of 36 projection inputs. Position uses the side length of the enclosing square as the
common distance unit:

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
The normalized coordinates provide a common spatial frame across sizes.
Local features also depend on the spacing of the input pixel grid.
Inspection measures how the resulting model generalizes to new resolutions.

### Local pixel features

For the current image `Z`, let `p=(R,G,B)` be a pixel and `μ` be its per-channel
mean in a centered 3×3 window, including the pixel itself. At the border the
mean uses only in-bounds pixels. Let `r=p−μ`. Each pixel carries these 12 values:

| Channels | Values |
|---|---|
| 1–3 | RGB values `p` |
| 4 | RGB magnitude `sqrt(R² + G² + B²)` |
| 5–7 | Signed per-channel residuals `r` |
| 8 | Euclidean distance to the local mean color `sqrt(sum(r²))` |
| 9–11 | Per-channel squared residuals `r²` |
| 12 | Magnitude of the squared residual vector `sqrt(sum(r⁴))` |

The signed residuals encode the direction of local contrast. The squared
residuals and norms expose its magnitude alongside the original color.
These features are computed from the current image at each model call and
shared by the conditional and null branches. The fixed window gives the model
one pixel of local context on each side at any resolution.

#### Local detail across resolutions

RIPPLE treats each value as a color sample at a point. The 3×3 mean averages
nine neighboring samples in the interior, with no fixed footprint in
normalized image coordinates. The noise source draws each RGB channel
independently from a uniform distribution at every point. Changing the grid
size changes how many draws there are, while the joint distribution of the
nine noise values stays the same. The local features therefore have the same
distribution at interior noise pixels across resolutions. For example, the
expected squared residual for one channel is `(1 - 1/9) / 12 = 2/27`.

For a structured image, adding samples brings neighbors closer together.
Residuals can shrink on smooth gradients, and a finer grid can reveal
texture or small strokes that a coarser grid missed. The squared residual is
a measure of local detail energy at the current sampling scale. Providing it
alongside the signed residual, RGB values, and noise coefficient gives the
model a way to distinguish local structure from noise. The same feature rule
applies at every resolution, and independent noise has the same local
statistics. The response to real image content depends on which details the
grid resolves.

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

The block MLPs have the same structure with independent parameters between stages:
`D -> 4*D -> SiLU -> dropout -> D -> dropout`. Attention also has an output
projection and dropout. MLP/attention-output dropout defaults to 0.1;
attention-weight dropout defaults to zero. All attention is bidirectional.

### Velocity heads

After the blocks, the model applies per-pixel LayerNorm and concatenates the 12
input pixel features onto each normalized pixel vector. The head applies
`(D+12) -> 4*(D+12) -> SiLU -> dropout -> 3`, then applies `tanh` to the final
projection, giving one bounded velocity per RGB channel before guidance.

The final projection's weights and biases initialize to zero, giving
exactly zero velocity at initialization. The expansion uses fan-in-scaled
random weights. The block attention outputs and MLP compression layers also
use fan-in-scaled random weights, so each residual update starts at zero through
its AdaLN gate. On the first backward pass, the readout receives gradients
at its final projection. Gradients reach earlier layers once that projection
updates.

### Attention and memory

For `P=H*W` pixels and `T` workspace tokens, each block performs two `P*T`
cross-attention interactions and two `T*T` workspace self-attention interactions
per head, rather than `P*P` pixel self-attention. Preprocess and postprocess
are separate workspace transformer modules. AdaLN projections and the shared
coefficient MLP provide numeric conditioning throughout.

PyTorch scaled-dot-product attention uses an available backend, including
FlashAttention when supported. Write queries are chunked (4096 pixels by
default), reusing workspace K/V across chunks. The velocity head also
processes pixels in chunks to bound its expanded activations. Image K/V are refreshed every
read. Persistent image features still require `P*D` values, and per-pixel MLPs
still cost computation. Gradient checkpointing recomputes whole blocks during
backward.

## Training: direct-path velocity

Let X be a clean drawing of the requested class, Y a different-class drawing
selected from the same minibatch, and N independent uniform RGB noise in
`[0,1]`. Coefficients refer to full-image mixtures:

```text
Z = a*X + b*N + c*Y
r = b / (b+c)
base = r*N + (1-r)*Y
velocity_target = X - base
```

For a fixed base, `Z=a*X+(1-a)*base`, so the target is the derivative with respect
to progress `a`. The N:Y ratio stays fixed along each direct training path.
Pure generation targets `X-N`, and pure editing targets `X-Y`.
The terminal X vertex has no unique N:Y ratio, so sampled training mixtures
exclude it. Explicit terminal-X diagnostic probes use a finite zero placeholder.

### Coefficient sampling

Each example starts with a continuous draw from `Dirichlet(1,1,1)`. A single
categorical draw selects one edge or keeps the interior sample. Each edge gets
probability `(1 - dropped_coefficient)^4 / 3`, favoring projections from nearby
interior points. To project, set the missing coefficient to zero and
renormalize the other two. On N–Y, half of the projections stay on the open
edge. The other half become N or Y, with odds given by the projected N and Y
weights. This includes all three kinds of inference start: pure noise, a clean
source, and a source mixed with noise.

| Location | Expected share with a different-class source |
|---|---:|
| Interior | 2/3 |
| Open X–N edge | 1/9 |
| Open X–Y edge | 1/9 |
| Open N–Y edge | 1/18 |
| N corner | 1/36 |
| Y corner | 1/36 |
| X corner | 0 |

The final coefficients determine Z, model conditioning, and the velocity
target. If a batch has no different-class source, its Y weight is folded
into N. Explicit coefficients bypass this sampling procedure.

### Loss

In one forward pass, the model predicts velocity from `Z`, the target class,
and the final ABC coefficients. Class conditioning drops to all-PAD for 10%
of training examples, with ABC still supplied. This trains both branches used
for classifier-free guidance.

```text
error = prediction - velocity_target
pixel_loss = mean(error²)
gradient_loss = mean(diff_x(error)²) + mean(diff_y(error)²)
loss = pixel_loss + gradient_loss_weight * gradient_loss
```

The differences are taken between adjacent pixels along each spatial axis.
Because this loss measures differences of the **prediction error**, a sharp
edge incurs zero gradient loss when its velocity differences match the target.
The gradient term is part of the objective in training and validation. RGB
loss curves and triangle maps report pixel velocity MSE.

## Entry points and settings

Each dataset has three configuration entry points backed by shared workflows.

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

The entry-point `CONFIG` objects select dataset-specific settings.
`TrainingConfig`, `InspectionConfig`, and `GalleryConfig` define shared defaults.

### Datasets and class IDs

Both datasets expose RGB tensors, class IDs and matching class vocabularies.
MNIST uses its official 60,000 training and 10,000 test examples. Omniglot uses
the 964 classes of its background set. It holds out every fifth drawing in each
class, yielding 16 training and 4 held-out drawings per class, or 15,424 training
and 3,856 held-out drawings. Class names and drawing filenames are sorted to
keep IDs and split membership stable. This is a same-class holdout within
the background set. Both datasets retain their native foreground/background
polarity and repeat grayscale values across three RGB channels.

All class IDs are saved alongside the dataset's class names. `CLASS_IDS` selects
the subset shown by previews, inspection and inference. Omniglot defaults to ten
selected IDs for readable galleries while training on its full vocabulary.
Noncontiguous selections are supported; cyclic edits stay within the selected
class list. Downloaded data is cached under the root `data/` folder.

## Training and checkpoints

Both runs default to 20 epochs. AdamW updates the model and class embeddings
with learning rate 1e-4, zero weight decay, and gradient clipping at norm 1.
Gradient checkpointing is enabled. Supported CUDA devices use BF16 automatically; FP32 remains
available. Training dimensions, optimizer settings and plotting controls are
editable in each dataset's `train.py` configuration or through its command line:

```bash
python MNIST/train.py --width 256 --heads 4 --token-count 100 --output MNIST/models/width256
python omniglot/train.py --epochs 30 --batch-size 16 --output omniglot/models/run30
python MNIST/train.py --help
```

The model and vocabulary have frozen EMA copies, updated every optimizer step
with decay 0.999. EMA weights are used for validation, previews and checkpoints.
By default, epoch validation processes the first 25 held-out examples in
one-image batches. The source-free fallback folds Y into N, so this curve
measures the generation path. The fixed-triplet loss maps also probe edits.
Validation and triangle maps use the requested class without conditioning dropout.
Resizing uses antialiased bicubic interpolation. Loss windows appear every 1000
optimizer steps, showing total velocity loss, RGB-channel MSE, and the raw
horizontal and vertical gradient MSEs before weighting. Epoch sample grids also
appear. Displays use ordinary blocking `plt.show()`—close each window
to continue. `--no-show-plots` saves figures without opening windows.

The default checkpoint folders are:

```text
MNIST/models/ripple/
omniglot/models/ripple/
```

Checkpoint metadata selects the architecture: `ripple_velocity_adaln_v3` for
the local-feature MLP head and `ripple_velocity_adaln_v2` for the RGB-input
linear head. Each file group contains EMA model weights, EMA vocabulary weights,
and the run configuration:

```text
MNIST_E0001_rift.safetensors
MNIST_E0001_conditioner.safetensors
MNIST_E0001_config.json

Omniglot_E0001_rift.safetensors
Omniglot_E0001_conditioner.safetensors
Omniglot_E0001_config.json
```

With `RESUME_TRAINING=True`, the trainer continues from the latest complete
epoch in the selected output folder. The checkpoint supplies the architecture,
image size, and class vocabulary. Epoch and step numbering continue, and
`--epochs` is the total target epoch. For example, run
`python MNIST/train.py --epochs 30` to continue an epoch-20 checkpoint through
epoch 30.

New checkpoints save a latest training-state file with the live model and
vocabulary, AdamW state, RNG state, and loss history. EMA-only checkpoints also
support resuming: training starts from the EMA weights with a fresh optimizer.
Resume starts at an epoch boundary. Use `--no-resume-training` with a fresh
`--output` folder to start a separate experiment. Set `MODEL_PATH` in inspection
or inference to open a checkpoint from a custom run folder.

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
- Saved optimizer-step, RGB-channel and EMA validation loss curves.
- Fixed-triplet velocity-loss triangles with evenly spaced ABC probes.
- Simulated sampling density for the current training sampler, with open-edge and corner shares.

Choose sections with `RUN_*` and `SHOW_*` fields in `InspectionConfig` or the
entry-point configuration. `SHOW_FIGURES` controls blocking plot windows;
`SAVE_FIGURES` exports figures and diagnostic data to
`<dataset>/media/inspection/`. `MODEL_PATH` selects an explicit checkpoint;
otherwise the newest matching checkpoint in `models/ripple/` is used.

The density figure simulates `SAMPLING_DENSITY_SAMPLES` draws (10,000 by default)
through the configured continuous sampler, assuming a different-class source is available. Equal-area triangles count interior
draws. Edge and corner labels report their shares of all draws. This plot
describes the sampling policy through simulation and requires no training log.

### Velocity-loss triangles

Each diagnostic fixes held-out X/N/Y images and constructs a fresh
`Z=aX+bN+cY` at every probe. It compares the model's conditional velocity with
the true direct-path target, without CFG or rollouts. A single evenly spaced
probe set covers the interior, open edges, and both starting corners.

Maps show their X/N/Y images and use a fixed logarithmic color scale across
training snapshots. Dots mark real evaluations; colors interpolate between them.
Separate RGB maps are optional. The sweep omits terminal X because it has no
unique velocity target. Absolute error near pure noise also reflects ambiguity
about the exact desired character instance.

Training evaluates the same fixed held-out cases/noise on its EMA model every
1000 optimizer steps and at the final partial interval. PNGs and per-probe JSON
are saved as `triangle_losses_step_XXXXXXX.*` in the run folder. Sweeps preserve
RNG, module modes, weights and gradients and add batched inference time.

```bash
python MNIST/train.py --triangle-loss-every 1000 --triangle-loss-rgb
python omniglot/train.py --triangle-loss-batch-size 4
python MNIST/train.py --triangle-loss-every 0
```

`TRIANGLE_LOSS_DIVISIONS` controls the number of subdivisions per side.
The default of 20 gives 230 probes per triplet.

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
of the diagnostic probe spacing. At a=1 there is no additional movement.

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
| `modules/endpoint_diffusion.py` | Continuous coefficient sampling, edge projection, mixtures and velocity targets |
| `modules/triangle_sampling.py` | Guided velocity integration, progress bars and traces |
| `modules/velocity_diagnostics.py` | Evenly spaced velocity-loss maps, probe exports and sampling density |
| `tests/test_*.py` | Automated dataset, model, sampler, gallery, profiling and plot checks |

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The suite uses local synthetic fixtures and small models. It checks the sampler's
interior, edge, and corner frequencies, the 12 pixel features, zero-velocity
initialization, gradient loss, checkpoint loading, and inspection exports.
CUDA checks run when a GPU is available.

RIPPLE uses the root [MIT license](LICENSE).
