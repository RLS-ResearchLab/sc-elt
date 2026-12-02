"""Transformer building blocks shared by the ViT-VAE and the DiT models.

- patchify / unpatchify
- positional encodings: absolute 2D sin-cos (added to tokens) or axial 2D RoPE (applied to q, k)
- attention: ``MultiHeadAttention`` and its RoPE subclass, selected through ``ATTENTIONS``
- a pre-norm transformer block and backbone
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..registry import Registry

# ---------------------------------------------------------------------------
# Patchify / unpatchify
# ---------------------------------------------------------------------------


def patchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """(B, C, H, W) -> (B, N, C * P * P) with N = (H / P) * (W / P)."""
    if x.ndim == 3:
        x = x.unsqueeze(0)
    B, C, H, W = x.shape
    if H % patch_size or W % patch_size:
        raise ValueError(f"Image size {H}x{W} is not divisible by patch size {patch_size}")
    h, w = H // patch_size, W // patch_size
    x = x.reshape(B, C, h, patch_size, w, patch_size)
    x = x.permute(0, 2, 4, 3, 5, 1)
    return x.reshape(B, h * w, patch_size * patch_size * C).contiguous()


def unpatchify(x: torch.Tensor, patch_size: int, out_channels: int, h: int, w: int) -> torch.Tensor:
    """(B, N, C * P * P) -> (B, C, H, W). Inverse of :func:`patchify`."""
    if x.ndim == 2:
        x = x.unsqueeze(0)
    B, N, _ = x.shape
    gh, gw = h // patch_size, w // patch_size
    if gh * gw != N:
        raise ValueError(f"{N} tokens do not match a {h}x{w} image with patch size {patch_size}")
    x = x.reshape(B, gh, gw, patch_size, patch_size, out_channels)
    x = x.permute(0, 5, 1, 3, 2, 4)
    return x.reshape(B, out_channels, h, w).contiguous()


# ---------------------------------------------------------------------------
# Positional encodings
# ---------------------------------------------------------------------------


def build_2d_positions(grid_h: int, grid_w: int) -> torch.Tensor:
    """(grid_h * grid_w, 2) integer (row, col) coordinates in raster order."""
    n = torch.arange(grid_h * grid_w)
    return torch.stack([n // grid_w, n % grid_w], dim=-1)


def build_1d_sincos_pos_embed(dim: int, positions: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """(N,) positions -> (N, dim) interleaved [sin, cos] embedding."""
    assert dim % 2 == 0, "dimension must be even"
    i = torch.arange(0, dim, 2, dtype=positions.dtype, device=positions.device)
    inv_freq = 1.0 / (base ** (i / dim))
    theta = torch.outer(positions, inv_freq)
    embed = torch.stack([torch.sin(theta), torch.cos(theta)], dim=-1)
    return embed.reshape(positions.shape[0], dim)


def build_2d_sincos_pos_embed(d_model: int, grid_h: int, grid_w: int) -> torch.Tensor:
    """(grid_h * grid_w, d_model): half the channels encode the row, half the column."""
    assert d_model % 4 == 0, "d_model must be divisible by 4"
    positions = build_2d_positions(grid_h, grid_w)
    rows = build_1d_sincos_pos_embed(d_model // 2, positions[:, 0])
    cols = build_1d_sincos_pos_embed(d_model // 2, positions[:, 1])
    return torch.cat([rows, cols], dim=-1)


class SinCosPositionalEmbedding(nn.Module):
    """Adds a fixed 2D sin-cos embedding to the token sequence."""

    def __init__(self, d_model: int, grid_h: int, grid_w: int):
        super().__init__()
        embed = build_2d_sincos_pos_embed(d_model, grid_h, grid_w)
        self.register_buffer("embed", embed, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.embed


def build_absolute_pos_embed(attention_type: str, d_model: int, grid_h: int, grid_w: int) -> nn.Module:
    """Absolute embedding for attention types that do not encode position themselves.

    RoPE attention encodes position inside attention, so it gets an identity here.
    """
    if ATTENTIONS.get(attention_type).encodes_position:
        return nn.Identity()
    return SinCosPositionalEmbedding(d_model, grid_h, grid_w)


def build_rope_cache(dim: int, seq_len: int, base: float = 10000.0):
    """1D RoPE tables: (cos, sin), each (seq_len, dim // 2)."""
    assert dim % 2 == 0, "the dimension must be even"
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    theta = torch.outer(torch.arange(seq_len, dtype=torch.float32), inv_freq)
    return torch.cos(theta), torch.sin(theta)


def build_rope_cache_2d(dim: int, grid_h: int, grid_w: int, base: float = 10000.0):
    """Axial 2D RoPE tables for a (grid_h, grid_w) token grid: (cos, sin), each (N, dim // 2)."""
    assert dim % 4 == 0, "dim must be divisible by 4"
    positions = build_2d_positions(grid_h, grid_w)
    cos_h, sin_h = build_rope_cache(dim // 2, grid_h, base)
    cos_w, sin_w = build_rope_cache(dim // 2, grid_w, base)
    rows, cols = positions[:, 0], positions[:, 1]
    cos = torch.cat([cos_h[rows], cos_w[cols]], dim=-1)
    sin = torch.cat([sin_h[rows], sin_w[cols]], dim=-1)
    return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, heads, N, head_dim); cos/sin: (N, head_dim // 2)."""
    cos = torch.cat([cos, cos], dim=-1)[None, None]
    sin = torch.cat([sin, sin], dim=-1)[None, None]
    return x * cos + rotate_half(x) * sin


def apply_rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first half of head_dim with the row tables and the second half with the column tables."""
    half = x.shape[-1] // 2
    quarter = half // 2
    x_h = apply_rope(x[..., :half], cos[..., :quarter], sin[..., :quarter])
    x_w = apply_rope(x[..., half:], cos[..., quarter:], sin[..., quarter:])
    return torch.cat([x_h, x_w], dim=-1)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """(B, N, D) -> (B, heads, N, D / heads)"""
    B, N, D = x.shape
    return x.reshape(B, N, n_heads, D // n_heads).permute(0, 2, 1, 3)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """(B, heads, N, head_dim) -> (B, N, heads * head_dim)"""
    B, H, N, d = x.shape
    return x.permute(0, 2, 1, 3).reshape(B, N, H * d)


@dataclass
class AttentionConfig:
    d_model: int
    n_heads: int
    attention_type: str  # a key of ATTENTIONS
    dropout: float = 0.0
    bias: bool = True
    grid_h: int | None = None
    grid_w: int | None = None


ATTENTIONS = Registry("attention type")


@ATTENTIONS.register("mha")
class MultiHeadAttention(nn.Module):
    """Multi-head self-attention. Subclasses change how queries and keys are rotated."""

    encodes_position = False

    def __init__(self, cfg: AttentionConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError(f"d_model {cfg.d_model} is not divisible by n_heads {cfg.n_heads}")
        self.n_heads = cfg.n_heads
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)

    def rotate(self, q: torch.Tensor, k: torch.Tensor):
        return q, k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = (split_heads(t, self.n_heads) for t in self.qkv(x).chunk(3, dim=-1))
        q, k = self.rotate(q, k)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(merge_heads(out))


@ATTENTIONS.register("rope")
class RoPEAttention(MultiHeadAttention):
    """Multi-head attention with axial 2D rotary position embedding on q and k."""

    encodes_position = True

    def __init__(self, cfg: AttentionConfig):
        super().__init__(cfg)
        if cfg.grid_h is None or cfg.grid_w is None:
            raise ValueError("RoPE attention needs grid_h and grid_w")
        cos, sin = build_rope_cache_2d(cfg.d_model // cfg.n_heads, cfg.grid_h, cfg.grid_w)
        self.register_buffer("cos_cache", cos, persistent=False)
        self.register_buffer("sin_cache", sin, persistent=False)

    def rotate(self, q: torch.Tensor, k: torch.Tensor):
        return (
            apply_rope_2d(q, self.cos_cache, self.sin_cache),
            apply_rope_2d(k, self.cos_cache, self.sin_cache),
        )


def build_attention(cfg: AttentionConfig) -> nn.Module:
    return ATTENTIONS.build(cfg.attention_type, cfg)


# ---------------------------------------------------------------------------
# Transformer
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(in_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(x)


class TransformerBlock(nn.Module):
    """Pre-norm block: x + attn(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, attn_cfg: AttentionConfig, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(attn_cfg.d_model)
        self.norm2 = nn.LayerNorm(attn_cfg.d_model)
        self.attn = build_attention(attn_cfg)
        self.mlp = MLP(attn_cfg.d_model, attn_cfg.d_model, mlp_ratio, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TransformerBackbone(nn.Module):
    def __init__(self, attn_cfg: AttentionConfig, depth: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.blocks = nn.ModuleList(TransformerBlock(attn_cfg, mlp_ratio, dropout) for _ in range(depth))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x
