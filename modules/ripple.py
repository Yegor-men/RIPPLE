"""RIPPLE: Resolution Invariant Pixel Processing through Latent Exchange.

Each block preprocesses the text/PAD workspace, reads pixels, independently
postprocesses the updated workspace, then writes back to pixels. ABC-conditioned
gated AdaLN drives the stages; the new model predicts one bounded RGB velocity.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def pixel_coordinates(batch, height, width, device, jitter=0.):
    """Cell centers (x,y), in units of the enclosing square's side length."""
    row, col = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    xy = torch.stack((col + .5 - width / 2, row + .5 - height / 2), -1).float().reshape(1, -1, 2)
    xy = xy.expand(batch, -1, -1)
    if jitter:
        xy = xy + (torch.rand_like(xy) - .5) * jitter
    return xy / max(height, width)


def local_pixel_features(image):
    """Group RGB, signed residuals and squared residuals with their channel norms."""
    local_mean = F.avg_pool2d(image, kernel_size=3, stride=1, padding=1, count_include_pad=False)
    residual = image - local_mean
    squared_residual = residual.square()
    groups = (image, residual, squared_residual)
    return torch.cat([feature for group in groups
                      for feature in (group, torch.linalg.vector_norm(group, dim=1, keepdim=True))], dim=1)


def split_heads(value, heads):
    return value.unflatten(-1, (heads, value.shape[-1] // heads)).transpose(-3, -2)


def merge_heads(value):
    return value.transpose(-3, -2).flatten(-2)


class RotaryEmbedding(nn.Module):
    """1D RoPE on workspace Q/K; image positions use 2D Fourier coordinates."""
    def __init__(self, head_dim, base=10000.):
        super().__init__()
        if head_dim < 2 or head_dim % 2:
            raise ValueError("RoPE requires an even Q/K width per head")
        if not math.isfinite(base) or base <= 1:
            raise ValueError("RoPE base must be finite and greater than one")
        self.register_buffer("inverse_frequencies", base ** (-torch.arange(0, head_dim, 2).float() / head_dim),
                             persistent=False)

    def forward(self, value):
        # Keep angles in float32 even under mixed precision; never rotate V.
        positions = torch.arange(value.shape[-2], device=value.device, dtype=torch.float32)
        angles = positions[:, None] * self.inverse_frequencies.float()
        cosine, sine = angles.cos().to(value.dtype), angles.sin().to(value.dtype)
        even, odd = value[..., 0::2], value[..., 1::2]
        return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2)


def linear(input_dim, output_dim, variance_scaling=True):
    """Fan-in-scaled truncated-normal weights with variance correction and zero bias."""
    layer = nn.Linear(input_dim, output_dim)
    std = (input_dim ** -.5) / (.87962566103423978 if variance_scaling else 1.)
    nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
    nn.init.zeros_(layer.bias)
    return layer


class TokenMLP(nn.Module):
    """The same dim → 4*dim → dim SiLU MLP in every attention stage."""
    def __init__(self, dim, dropout=.1):
        super().__init__()
        self.up = linear(dim, 4 * dim)
        self.activation = nn.SiLU()
        self.hidden_dropout = nn.Dropout(dropout)
        self.down = linear(4 * dim, dim)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, value):
        hidden = self.hidden_dropout(self.activation(self.up(value)))
        return self.output_dropout(self.down(hidden))


class CoefficientEmbedding(nn.Module):
    """One immutable Fourier/MLP embedding of a(X), b(N), c(Y) per forward."""
    def __init__(self, dim, frequencies=6):
        super().__init__()
        self.register_buffer("frequencies", 2. ** torch.arange(frequencies), persistent=False)
        self.mlp = nn.Sequential(linear(3 + 6 * frequencies, dim), nn.SiLU(), linear(dim, dim))

    def forward(self, coefficients):
        # Raw coefficients retain endpoint identity even for periodic features.
        phase = coefficients.float()[..., None] * (math.pi * self.frequencies.float())
        features = torch.cat((coefficients.float(), phase.sin().flatten(1), phase.cos().flatten(1)), -1)
        return self.mlp(features.to(self.mlp[0].weight.dtype))


def modulation_projection(dim):
    """AdaLN-Zero: separate scale/shift/gate outputs, initially identity residuals."""
    projection = linear(dim, 3 * dim)
    nn.init.zeros_(projection.weight)
    nn.init.zeros_(projection.bias)
    return nn.Sequential(nn.SiLU(), projection)


def modulated_input(value, norm, projection, conditioning):
    normalized = norm(value)
    if conditioning is None:
        raise ValueError("Adaptive stages require the coefficient embedding")
    gamma, beta, alpha = projection(conditioning).chunk(3, dim=-1)
    return normalized * (1 + gamma[:, None]) + beta[:, None], alpha[:, None]


class CrossAttentionBlock(nn.Module):
    """Pre-LN attention with output projection, optional query skip, residual MLP."""
    def __init__(self, query_dim, context_dim, heads=1, qk_channels=None, v_channels=None,
                 dropout=.1, attention_dropout=0.,
                 query_rope=False, key_rope=False, rope_base=10000.):
        super().__init__()
        qk_channels = context_dim if qk_channels is None else qk_channels
        v_channels = qk_channels if v_channels is None else v_channels
        if min(heads, qk_channels, v_channels) < 1 or qk_channels % heads or v_channels % heads:
            raise ValueError("Cross-attention widths must be positive and divisible by its head count")
        self.heads, self.attention_dropout = heads, attention_dropout
        self.query_rope = RotaryEmbedding(qk_channels // heads, rope_base) if query_rope else nn.Identity()
        self.key_rope = RotaryEmbedding(qk_channels // heads, rope_base) if key_rope else nn.Identity()
        self.query_norm = nn.LayerNorm(query_dim, elementwise_affine=False)
        self.context_norm = nn.LayerNorm(context_dim)
        self.query, self.key = linear(query_dim, qk_channels), linear(context_dim, qk_channels)
        self.value, self.attention_out = linear(context_dim, v_channels), linear(v_channels, query_dim)
        self.attention_output_dropout = nn.Dropout(dropout)
        self.mlp_norm = nn.LayerNorm(query_dim, elementwise_affine=False)
        self.mlp = TokenMLP(query_dim, dropout)
        self.attention_modulation = modulation_projection(query_dim)
        self.mlp_modulation = modulation_projection(query_dim)

    def project_context(self, context):
        """Project the current context; these values are valid until it changes."""
        normalized = self.context_norm(context)
        return self.key_rope(split_heads(self.key(normalized), self.heads)), split_heads(self.value(normalized), self.heads)

    def forward(self, queries, context=None, *, keys=None, values=None, conditioning=None):
        if keys is None or values is None:
            keys, values = self.project_context(context)
        normalized, attention_gate = modulated_input(queries, self.query_norm, self.attention_modulation, conditioning)
        q = self.query_rope(split_heads(self.query(normalized), self.heads))
        attended = F.scaled_dot_product_attention(q, keys, values,
                                                  dropout_p=self.attention_dropout if self.training else 0.)
        message = self.attention_output_dropout(self.attention_out(merge_heads(attended)))
        value = queries + attention_gate * message
        normalized, mlp_gate = modulated_input(value, self.mlp_norm, self.mlp_modulation, conditioning)
        return value + mlp_gate * self.mlp(normalized)


class WorkspaceBlock(nn.Module):
    """Bidirectional workspace attention and MLP, each with a residual."""
    def __init__(self, dim, heads, dropout=.1, attention_dropout=0., rope_base=10000.):
        super().__init__()
        self.heads, self.attention_dropout = heads, attention_dropout
        self.rope = RotaryEmbedding(dim // heads, rope_base)
        self.attention_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.query, self.key, self.value = (linear(dim, dim) for _ in range(3))
        self.attention_out = linear(dim, dim)
        self.attention_output_dropout = nn.Dropout(dropout)
        self.mlp_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = TokenMLP(dim, dropout)
        self.attention_modulation = modulation_projection(dim)
        self.mlp_modulation = modulation_projection(dim)

    def forward(self, value, conditioning=None):
        normalized, attention_gate = modulated_input(value, self.attention_norm, self.attention_modulation, conditioning)
        q, k, v = (split_heads(proj(normalized), self.heads) for proj in (self.query, self.key, self.value))
        q, k = self.rope(q), self.rope(k)
        attended = F.scaled_dot_product_attention(q, k, v,
                                                  dropout_p=self.attention_dropout if self.training else 0.)
        value = value + attention_gate * self.attention_output_dropout(self.attention_out(merge_heads(attended)))
        normalized, mlp_gate = modulated_input(value, self.mlp_norm, self.mlp_modulation, conditioning)
        return value + mlp_gate * self.mlp(normalized)


class ImageWriteBlock(CrossAttentionBlock):
    """One shared workspace-to-pixel update, chunked over pixels with a residual."""
    def __init__(self, dim, heads, query_chunk_size, qk_channels=None, v_channels=None,
                 dropout=.1, attention_dropout=0., rope_base=10000.):
        super().__init__(dim, dim, heads, qk_channels, v_channels,
                         dropout=dropout, attention_dropout=attention_dropout,
                         key_rope=True, rope_base=rope_base)
        self.query_chunk_size = query_chunk_size

    def forward(self, pixels, workspace, conditioning=None):
        keys, values = self.project_context(workspace)
        # Workspace remains fixed during this write, so all query chunks share K/V.
        chunks = [super(ImageWriteBlock, self).forward(chunk, keys=keys, values=values, conditioning=conditioning)
                  for chunk in pixels.split(self.query_chunk_size, dim=1)]
        return torch.cat(chunks, dim=1)


class RIPPLEBlock(nn.Module):
    """Preprocess/read/postprocess/write, each with independent parameters."""
    def __init__(self, dim, self_heads, read_heads, write_heads, query_chunk_size,
                 read_qk_channels=None, read_v_channels=None, write_qk_channels=None, write_v_channels=None,
                 dropout=.1, attention_dropout=0., rope_base=10000.):
        super().__init__()
        self.preprocess = WorkspaceBlock(dim, self_heads, dropout=dropout, attention_dropout=attention_dropout,
                                        rope_base=rope_base)
        self.read = CrossAttentionBlock(dim, dim, read_heads, read_qk_channels, read_v_channels,
                                        dropout=dropout, attention_dropout=attention_dropout,
                                        query_rope=True, rope_base=rope_base)
        self.postprocess = WorkspaceBlock(dim, self_heads, dropout=dropout, attention_dropout=attention_dropout,
                                         rope_base=rope_base)
        self.write = ImageWriteBlock(dim, write_heads, query_chunk_size, write_qk_channels, write_v_channels,
                                      dropout=dropout, attention_dropout=attention_dropout, rope_base=rope_base)

    def forward(self, state, pixels, conditioning):
        state = self.preprocess(state, conditioning)
        state = self.read(state, pixels, conditioning=conditioning)
        state = self.postprocess(state, conditioning)
        pixels = self.write(pixels, state, conditioning)
        return state, pixels


class RIPPLE(nn.Module):
    """Full-width pixels communicating through an evolving text/PAD workspace.

    Distinct preprocess/read/postprocess/write blocks run ``processor_repeats`` times.
    Pixel and text/PAD states carry forward, without pixel-to-pixel attention.
    """
    def __init__(self, c_channels=3, d_channels=512, token_count=100,
                 num_heads=None, block_count=6, processor_repeats=1, pos_freq=6,
                 coordinate_jitter=1., dropout=.1, attention_dropout=0., checkpointing=True,
                 query_chunk_size=4096, read_heads=None, write_heads=None,
                 read_qk_channels=None, read_v_channels=None,
                 write_qk_channels=None, write_v_channels=None, rope_base=10000.,
                 coefficient_frequencies=6, local_features=False):
        super().__init__()
        num_heads = max(1, d_channels // 64) if num_heads is None else num_heads
        read_heads = num_heads if read_heads is None else read_heads
        write_heads = num_heads if write_heads is None else write_heads
        dimensions = (c_channels, d_channels, token_count, num_heads, block_count, processor_repeats,
                      pos_freq, query_chunk_size, read_heads, write_heads)
        optional = (read_qk_channels, read_v_channels, write_qk_channels, write_v_channels)
        if any(not isinstance(v, int) or v < 1 for v in dimensions) or d_channels % num_heads:
            raise ValueError("Positive integer dimensions/counts and width divisible by heads are required")
        if any(v is not None and (not isinstance(v, int) or v < 1) for v in optional):
            raise ValueError("Optional attention widths must be positive integers")
        if not math.isfinite(coordinate_jitter) or not 0 <= coordinate_jitter <= 1:
            raise ValueError("Coordinate jitter must be in [0,1] pixel-cell widths")
        if any(not math.isfinite(v) or not 0 <= v < 1 for v in (dropout, attention_dropout)):
            raise ValueError("Dropout probabilities must be finite and in [0,1)")
        self.c_channels, self.d_channels = c_channels, d_channels
        if not isinstance(coefficient_frequencies, int) or coefficient_frequencies < 1:
            raise ValueError("Coefficient frequencies must be a positive integer")
        self.coefficient_embedding = CoefficientEmbedding(d_channels, coefficient_frequencies)
        self.token_count = token_count
        self.num_heads, self.block_count, self.processor_repeats = num_heads, block_count, processor_repeats
        self.coordinate_jitter, self.checkpointing = coordinate_jitter, checkpointing
        self.register_buffer("frequencies", 2. ** torch.arange(pos_freq))
        self.local_features = local_features
        self.query_chunk_size = query_chunk_size
        pixel_channels = 3 * (c_channels + 1) if local_features else c_channels
        self.image_projection = linear(pixel_channels + 4 * pos_freq, d_channels)
        self.blocks = nn.ModuleList(
            RIPPLEBlock(d_channels, num_heads, read_heads, write_heads, query_chunk_size,
                                  read_qk_channels, read_v_channels, write_qk_channels, write_v_channels,
                                  dropout=dropout, attention_dropout=attention_dropout, rope_base=rope_base)
            for _ in range(block_count))
        self.output_norm = nn.LayerNorm(d_channels)
        if local_features:
            head_width = d_channels + pixel_channels
            rgb_projection = linear(4 * head_width, c_channels)
            nn.init.zeros_(rgb_projection.weight)
            self.velocity_head = nn.Sequential(
                linear(head_width, 4 * head_width), nn.SiLU(), nn.Dropout(dropout), rgb_projection,
            )
        else:
            self.velocity_head = linear(d_channels, c_channels, variance_scaling=False)

    def position_features(self, batch, height, width, device):
        coordinates = pixel_coordinates(batch, height, width, device,
                                         self.coordinate_jitter if self.training else 0.)
        phase = coordinates[..., None] * (2 * math.pi * self.frequencies.float())
        return torch.cat((phase.sin(), phase.cos()), -1).flatten(-2)

    def forward(self, image, text_conds=None, coefficients=None):
        if image.ndim != 4 or image.shape[1] != self.c_channels or min(image.shape[0], *image.shape[-2:]) < 1:
            raise ValueError("Expected nonempty BCHW pixels with the configured channels")
        batch, _, height, width = image.shape
        position = self.position_features(batch, height, width, image.device).to(self.image_projection.weight.dtype)
        raw_pixels = local_pixel_features(image) if self.local_features else image
        raw_pixels = raw_pixels.flatten(2).transpose(1, 2).to(position)
        points = torch.cat((raw_pixels, position), -1)
        initial_pixels = self.image_projection(points)
        from modules.endpoint_diffusion import validate_triangle_weights
        if coefficients is None:
            raise ValueError("Supply explicit a(X), b(N), c(Y) coefficients for AdaLN conditioning")
        weights = validate_triangle_weights(coefficients, image, "editing")
        conditioning = self.coefficient_embedding(weights)
        conditions = text_conds if isinstance(text_conds, list) else [text_conds]
        predictions = []
        for condition in conditions:
            pixels = initial_pixels
            if condition is None:
                raise ValueError("Supply conditioning embeddings; null conditioning is an all-PAD sequence")
            if condition.shape != (batch, self.token_count, self.d_channels):
                raise ValueError("Conditioning must have [B,token_count,d_channels] shape")
            output = condition.to(initial_pixels)
            for _ in range(self.processor_repeats):
                for block in self.blocks:
                    if self.checkpointing and self.training and torch.is_grad_enabled():
                        output, pixels = checkpoint(block, output, pixels, conditioning, use_reentrant=False)
                    else:
                        output, pixels = block(output, pixels, conditioning)
            if self.local_features:
                # Bound the expanded MLP activations for large images.
                pixel_chunks = pixels.split(self.query_chunk_size, dim=1)
                raw_chunks = raw_pixels.split(self.query_chunk_size, dim=1)
                updates = []
                for pixel_chunk, raw_chunk in zip(pixel_chunks, raw_chunks):
                    features = self.output_norm(pixel_chunk)
                    updates.append(self.velocity_head(torch.cat((features, raw_chunk.to(features)), -1)))
                velocity = torch.cat(updates, dim=1).tanh()
            else:
                velocity = self.velocity_head(self.output_norm(pixels)).tanh()
            predictions.append(velocity.transpose(1, 2).reshape(batch, self.c_channels, height, width))
        return predictions
