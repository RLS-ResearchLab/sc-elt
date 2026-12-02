"""ViT-VAE (stage 1): a patch-based transformer encoder / decoder with a Gaussian latent.

A (B, 3, H, W) image becomes a (B, N, latent_dim) latent with N = (H / P) * (W / P).
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from .layers import AttentionConfig, TransformerBackbone, build_absolute_pos_embed, patchify, unpatchify

VAE_VARIANTS = {
    "T": {"d_model": 128, "depth": 4, "n_heads": 4},
    "S": {"d_model": 192, "depth": 6, "n_heads": 6},
    "B": {"d_model": 256, "depth": 6, "n_heads": 8},
    "L": {"d_model": 384, "depth": 12, "n_heads": 12},
    "XL": {"d_model": 512, "depth": 16, "n_heads": 16},
    "H": {"d_model": 768, "depth": 24, "n_heads": 24},
    "G": {"d_model": 1024, "depth": 32, "n_heads": 32},
}


@dataclass
class VAEConfig:
    image_size: int
    patch_size: int
    in_channels: int
    d_model: int
    n_heads: int
    depth: int
    latent_dim: int
    attention_type: str
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self):
        if self.image_size % self.patch_size:
            raise ValueError(f"image_size {self.image_size} is not divisible by patch_size {self.patch_size}")
        self.grid_h = self.grid_w = self.image_size // self.patch_size
        self.patch_dim = self.in_channels * self.patch_size**2

    def attention(self) -> AttentionConfig:
        return AttentionConfig(
            d_model=self.d_model,
            n_heads=self.n_heads,
            attention_type=self.attention_type,
            dropout=self.dropout,
            bias=self.bias,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
        )


class PatchEmbed(nn.Module):
    """Linear projection patch_dim -> d_model."""

    def __init__(self, patch_dim: int, d_model: int):
        super().__init__()
        self.embed = nn.Linear(patch_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(x)


class PatchProj(nn.Module):
    """Linear projection d_model -> patch_dim (inverse direction of PatchEmbed)."""

    def __init__(self, d_model: int, patch_dim: int):
        super().__init__()
        self.proj = nn.Linear(d_model, patch_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class VAEEncoder(nn.Module):
    """patchify -> embed -> (+ absolute position) -> transformer -> (mu, logvar)."""

    def __init__(self, config: VAEConfig):
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbed(config.patch_dim, config.d_model)
        self.pos_embed = build_absolute_pos_embed(config.attention_type, config.d_model, config.grid_h, config.grid_w)
        self.backbone = TransformerBackbone(config.attention(), config.depth, config.mlp_ratio, config.dropout)
        self.mu_logvar_head = nn.Linear(config.d_model, 2 * config.latent_dim)

    def forward(self, x: torch.Tensor):
        """(B, C, H, W) -> mu, logvar, each (B, N, latent_dim)."""
        x = self.pos_embed(self.patch_embed(patchify(x, self.config.patch_size)))
        mu, logvar = self.mu_logvar_head(self.backbone(x)).chunk(2, dim=-1)
        return mu, logvar


class VAEDecoder(nn.Module):
    """latent -> project -> (+ absolute position) -> transformer -> patches -> image."""

    def __init__(self, config: VAEConfig):
        super().__init__()
        self.config = config
        self.latent_proj = nn.Linear(config.latent_dim, config.d_model)
        self.pos_embed = build_absolute_pos_embed(config.attention_type, config.d_model, config.grid_h, config.grid_w)
        self.backbone = TransformerBackbone(config.attention(), config.depth, config.mlp_ratio, config.dropout)
        self.patch_proj = PatchProj(config.d_model, config.patch_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """(B, N, latent_dim) -> (B, C, H, W)."""
        x = self.backbone(self.pos_embed(self.latent_proj(z)))
        c = self.config
        return unpatchify(self.patch_proj(x), c.patch_size, c.in_channels, c.image_size, c.image_size)


class VAE(nn.Module):
    def __init__(self, config: VAEConfig):
        super().__init__()
        self.cfg = config
        self.encoder = VAEEncoder(config)
        self.decoder = VAEDecoder(config)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(logvar) * torch.exp(0.5 * logvar)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        mu, logvar = self.encoder(x)
        return {"recon": self.decoder(self.reparameterize(mu, logvar)), "mu": mu, "logvar": logvar}


def build_vae(cfg) -> VAE:
    model_cfg = cfg["model"]
    vae_cfg = model_cfg["vae"]
    if model_cfg["variant"] not in VAE_VARIANTS:
        raise ValueError(f"Unknown VAE variant '{model_cfg['variant']}', expected one of {list(VAE_VARIANTS)}")
    return VAE(
        VAEConfig(
            image_size=cfg["data"]["image_size"],
            patch_size=vae_cfg["patch_size"],
            in_channels=vae_cfg["in_channels"],
            latent_dim=vae_cfg["latent_dim"],
            attention_type=vae_cfg["attention_type"],
            mlp_ratio=vae_cfg.get("mlp_ratio", 4.0),
            dropout=vae_cfg.get("dropout", 0.0),
            bias=vae_cfg.get("bias", True),
            **VAE_VARIANTS[model_cfg["variant"]],
        )
    )
