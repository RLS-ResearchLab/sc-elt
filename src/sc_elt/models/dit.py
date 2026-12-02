"""DiT and Looped-DiT (stage 2): latent denoisers with adaLN-Zero conditioning.

``DiT`` applies its backbone once. ``LoopedDiT`` applies the same backbone ``loops`` times
(shared weights) and can read out the prediction of intermediate loops, which is what
inter-loop self-distillation (ILSD) trains on. Both return a :class:`DiTOutput`.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .layers import MLP, AttentionConfig, build_1d_sincos_pos_embed, build_absolute_pos_embed, build_attention

DIT_VARIANTS = {
    "DiT-Tiny": {"hidden_size": 192, "depth": 6, "num_heads": 3},
    "DiT-S": {"hidden_size": 384, "depth": 12, "num_heads": 6},
    "DiT-B": {"hidden_size": 768, "depth": 12, "num_heads": 12},
    "DiT-L": {"hidden_size": 1024, "depth": 24, "num_heads": 16},
    "DiT-XL": {"hidden_size": 1152, "depth": 28, "num_heads": 16},
    "DiT-XXL": {"hidden_size": 1536, "depth": 48, "num_heads": 24},
    "DiT-H": {"hidden_size": 1792, "depth": 48, "num_heads": 28},
    "DiT-G": {"hidden_size": 2048, "depth": 48, "num_heads": 32},
    "DiT-3B": {"hidden_size": 2560, "depth": 48, "num_heads": 40},
    "DiT-7B": {"hidden_size": 4096, "depth": 32, "num_heads": 32},
}
DEFAULT_LOOP_STEPS = 4
LOOPED_DIT_VARIANTS = {f"Looped-{name}": spec for name, spec in DIT_VARIANTS.items()}


@dataclass
class DiTConfig:
    latent_dim: int
    hidden_size: int
    depth: int
    num_heads: int
    mlp_ratio: float
    grid_h: int
    grid_w: int
    num_classes: int | None = None
    cfg_dropout: float = 0.1
    dropout: float = 0.0


@dataclass
class DiTOutput:
    """Model prediction for one denoising call.

    eps:          predicted noise, (B, N, latent_dim)
    var:          learned-variance interpolation, or None when ``learn_sigma`` is off
    intermediate: predicted noise read out after loop k, for each requested k (Looped-DiT only)
    """

    eps: torch.Tensor
    var: torch.Tensor | None = None
    intermediate: dict[int, torch.Tensor] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------


class TimestepEmbedder(nn.Module):
    """Sin-cos embedding of the integer timestep followed by an MLP."""

    def __init__(self, cfg: DiTConfig, num_timesteps: int):
        super().__init__()
        positions = torch.arange(num_timesteps, dtype=torch.long)
        self.register_buffer("embedding_cache", build_1d_sincos_pos_embed(cfg.hidden_size, positions))
        hidden = int(cfg.hidden_size * cfg.mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(cfg.hidden_size, hidden), nn.SiLU(), nn.Linear(hidden, cfg.hidden_size))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.embedding_cache[t])


class LabelEmbedder(nn.Module):
    """Class embedding with one extra "null" class, used for classifier-free guidance.

    During training, labels are replaced by the null class with probability ``cfg_dropout``.
    """

    def __init__(self, num_classes: int, hidden_size: int, cfg_dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(num_classes + 1, hidden_size)
        self.cfg_dropout = cfg_dropout
        self.null_index = num_classes

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if self.training and self.cfg_dropout > 0:
            drop = torch.rand(y.shape[0], device=y.device) < self.cfg_dropout
            y = torch.where(drop, self.null_index, y)
        return self.embedding(y)


class AdaLNModulation(nn.Module):
    """SiLU + Linear producing ``num_modulations`` vectors from the condition, zero-initialised."""

    def __init__(self, cfg: DiTConfig, num_modulations: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(cfg.hidden_size, cfg.hidden_size * num_modulations))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.mlp(c)


class AdaLN(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.hidden_size, elementwise_affine=False)

    def forward(self, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """Transformer block with adaLN-Zero: shift / scale / gate for attention and MLP."""

    def __init__(self, cfg: DiTConfig, attn_cfg: AttentionConfig):
        super().__init__()
        self.attn = build_attention(attn_cfg)
        self.mlp = MLP(cfg.hidden_size, cfg.hidden_size, cfg.mlp_ratio, cfg.dropout)
        self.adaLN_attn = AdaLN(cfg)
        self.adaLN_mlp = AdaLN(cfg)
        self.modulation = AdaLNModulation(cfg, num_modulations=6)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation(c).chunk(6, dim=-1)
        x = x + gate_a.unsqueeze(1) * self.attn(self.adaLN_attn(x, shift_a, scale_a))
        return x + gate_m.unsqueeze(1) * self.mlp(self.adaLN_mlp(x, shift_m, scale_m))


class DiTBackbone(nn.Module):
    def __init__(self, cfg: DiTConfig, attn_cfg: AttentionConfig):
        super().__init__()
        self.blocks = nn.ModuleList(DiTBlock(cfg, attn_cfg) for _ in range(cfg.depth))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, c)
        return x


class FinalLayer(nn.Module):
    """adaLN + zero-initialised linear readout to the output channels."""

    def __init__(self, cfg: DiTConfig, out_channels: int):
        super().__init__()
        self.modulation = AdaLNModulation(cfg, num_modulations=2)
        self.norm = AdaLN(cfg)
        self.linear = nn.Linear(cfg.hidden_size, out_channels)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.modulation(c).chunk(2, dim=-1)
        return self.linear(self.norm(x, shift, scale))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class DiT(nn.Module):
    """Diffusion transformer over a (grid_h * grid_w, latent_dim) token sequence."""

    def __init__(self, cfg: DiTConfig, attn_cfg: AttentionConfig, num_timesteps: int, learn_sigma: bool):
        super().__init__()
        self.cfg = cfg
        self.learn_sigma = learn_sigma
        self.in_channels = cfg.latent_dim
        self.out_channels = cfg.latent_dim * (2 if learn_sigma else 1)
        self.effective_num_classes = cfg.num_classes if cfg.num_classes is not None else 1

        self.pos_embed = build_absolute_pos_embed(attn_cfg.attention_type, cfg.hidden_size, cfg.grid_h, cfg.grid_w)
        self.x_embedder = nn.Linear(cfg.latent_dim, cfg.hidden_size)
        self.t_embedder = TimestepEmbedder(cfg, num_timesteps)
        self.y_embedder = LabelEmbedder(self.effective_num_classes, cfg.hidden_size, cfg.cfg_dropout)
        self.backbone = DiTBackbone(cfg, attn_cfg)
        self.final_layer = FinalLayer(cfg, self.out_channels)

    @property
    def latent_shape(self) -> tuple[int, int]:
        """Shape of one latent sample: (tokens, channels)."""
        return self.cfg.grid_h * self.cfg.grid_w, self.in_channels

    def condition(self, t: torch.Tensor, y: torch.Tensor | None) -> torch.Tensor:
        """Timestep + class embedding. ``y=None`` means unconditional (the null class)."""
        if y is None:
            y = torch.full((t.shape[0],), self.effective_num_classes, device=t.device, dtype=torch.long)
        return self.t_embedder(t) + self.y_embedder(y)

    def run_backbone(self, x, c, loops: int | None, readout: Iterable[int]):
        """Apply the backbone; returns the final hidden state and {loop: hidden} for ``readout``."""
        if loops not in (None, 1) or readout:
            raise ValueError("A non-looped DiT runs exactly one backbone pass")
        return self.backbone(x, c), {}

    def predict(self, x: torch.Tensor, c: torch.Tensor):
        """Final layer: hidden state -> (eps, var)."""
        out = self.final_layer(x, c)
        if self.learn_sigma:
            eps, var = out.chunk(2, dim=-1)
            return eps, var
        return out, None

    def forward(self, z, t, y=None, loops: int | None = None, readout: Iterable[int] = ()) -> DiTOutput:
        c = self.condition(t, y)
        x = self.pos_embed(self.x_embedder(z))
        x, hidden = self.run_backbone(x, c, loops, set(readout))
        eps, var = self.predict(x, c)
        intermediate = {k: self.predict(h, c)[0] for k, h in hidden.items()}
        return DiTOutput(eps=eps, var=var, intermediate=intermediate)


class LoopedDiT(DiT):
    """DiT whose backbone (shared weights) is applied ``loop_steps`` times.

    ``loops`` changes the number of passes at inference time; ``readout`` lists the
    intermediate loops whose predictions are returned in ``DiTOutput.intermediate``.
    """

    def __init__(
        self, cfg: DiTConfig, attn_cfg: AttentionConfig, num_timesteps: int, learn_sigma: bool, loop_steps: int
    ):
        super().__init__(cfg, attn_cfg, num_timesteps, learn_sigma)
        self.loop_steps = loop_steps

    def run_backbone(self, x, c, loops: int | None, readout: Iterable[int]):
        loops = self.loop_steps if loops is None else loops
        hidden = {}
        for k in range(1, loops + 1):
            x = self.backbone(x, c)
            if k in readout and k != loops:
                hidden[k] = x
        return x, hidden


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _dit_args(cfg, variant_spec: dict):
    block = cfg["model"]["dit"]
    dit_cfg = DiTConfig(
        latent_dim=block["latent_dim"],
        mlp_ratio=block["mlp_ratio"],
        grid_h=block["grid_h"],
        grid_w=block["grid_w"],
        num_classes=block["num_classes"],
        cfg_dropout=block["cfg_dropout"],
        dropout=block["dropout"],
        **variant_spec,
    )
    attn_cfg = AttentionConfig(
        d_model=dit_cfg.hidden_size,
        n_heads=dit_cfg.num_heads,
        attention_type=cfg["model"]["attention"]["type"],
        dropout=dit_cfg.dropout,
        grid_h=dit_cfg.grid_h,
        grid_w=dit_cfg.grid_w,
    )
    return dict(
        cfg=dit_cfg,
        attn_cfg=attn_cfg,
        num_timesteps=cfg["diffusion"]["timestep"],
        learn_sigma=cfg["diffusion"]["learn_sigma"],
    )


def _variant(cfg, table: dict) -> dict:
    name = cfg["model"]["variant"]
    if name not in table:
        raise ValueError(f"Unknown variant '{name}', expected one of {list(table)}")
    return table[name]


def build_dit(cfg) -> DiT:
    return DiT(**_dit_args(cfg, _variant(cfg, DIT_VARIANTS)))


def build_looped_dit(cfg) -> LoopedDiT:
    loop_steps = cfg["model"]["dit"].get("loop_steps", DEFAULT_LOOP_STEPS)
    return LoopedDiT(**_dit_args(cfg, _variant(cfg, LOOPED_DIT_VARIANTS)), loop_steps=loop_steps)
