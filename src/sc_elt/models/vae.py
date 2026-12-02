"""ViT-VAE (stage 1): patch-based transformer encoder/decoder with a Gaussian latent."""

from dataclasses import dataclass

import torch
import torch.nn as nn

from .layers import (
    AttentionConfig,
    PatchEmbed,
    PatchProj,
    TransformerBackbone,
    build_2d_sincos_pos_embed,
    patchify,
    unpatchify,
)

# ---------------------------------------------------------------------------
# 6. VAE
# ---------------------------------------------------------------------------
# 6. VAE Config 

@dataclass
class VAEConfig:
    image_size: int
    patch_size: int
    in_channels: int
    d_model: int
    n_heads: int
    depth: int
    latent_dim: int
    attention_type: str  # "mha" | "rope"
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    bias: bool = True
 
    def __post_init__(self):
        assert self.image_size % self.patch_size == 0, \
            f"image_size ({self.image_size}) must be divisible by patch_size ({self.patch_size})"
        self.grid_h = self.image_size // self.patch_size
        self.grid_w = self.image_size // self.patch_size
        self.patch_dim = self.in_channels * self.patch_size ** 2
 
 #---------------------------------------------------------------------------

class VAEEncoder(nn.Module):
    """
    patchify -> PatchEmbed -> (+sincos pos_embed if 'mha') -> TransformerBackbone
    -> mu_logvar_head -> split into mu, logvar.
    RoPE cache ownership lives inside RoPEAttention (built via TransformerBackbone's
    AttentionConfig) -- VAEEncoder itself doesn't touch rope machinery directly.
    """
    def __init__(self, config: VAEConfig):
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbed(patch_dim=config.patch_dim, d_model=config.d_model)
 
        if config.attention_type == "mha":
            pos_embed = build_2d_sincos_pos_embed(config.d_model, config.grid_h, config.grid_w)
            self.register_buffer("pos_embed", pos_embed, persistent=False)
 
        attn_cfg = AttentionConfig(
            d_model=config.d_model,
            n_heads=config.n_heads,
            attention_type=config.attention_type,
            dropout=config.dropout,
            bias=config.bias,
            grid_h=config.grid_h if config.attention_type == "rope" else None,
            grid_w=config.grid_w if config.attention_type == "rope" else None,
        )
        self.backbone = TransformerBackbone(
            attn_cfg, depth=config.depth, mlp_ratio=config.mlp_ratio, dropout=config.dropout
        )
        self.mu_logvar_head = nn.Linear(config.d_model, 2 * config.latent_dim)
 
    def forward(self, x: torch.Tensor):
        """x: (B, C, H, W) -> mu, logvar, each (B, N, latent_dim)"""
        x = patchify(x, patch_size=self.config.patch_size)
        x = self.patch_embed(x)
        if self.config.attention_type == "mha":
            x = x + self.pos_embed
        x = self.backbone(x)
        mu, logvar = self.mu_logvar_head(x).chunk(2, dim=-1)
        return mu, logvar

class VAEDecoder(nn.Module):
    """
    z -> latent_proj -> (+sincos pos_embed if 'mha') -> TransformerBackbone
    -> PatchProjection -> unpatchify.
    Owns its own rope_cache_2d (separate buffer from VAEEncoder's).
    """
    def __init__(self, config:VAEConfig):
        super().__init__()
        self.config = config
        self.latent_proj = nn.Linear(config.latent_dim,config.d_model)
        if config.attention_type == "mha":
            pos_embed = build_2d_sincos_pos_embed(d_model=config.d_model,grid_h=config.grid_h,grid_w=config.grid_w)
            self.register_buffer("pos_embed",pos_embed,persistent=False)
        
        attn_cfg = AttentionConfig(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    attention_type=config.attention_type,
                    dropout=config.dropout,
                    bias=config.bias,
                    grid_h = config.grid_h if config.attention_type == "rope" else None,
                    grid_w=config.grid_w if config.attention_type == "rope" else None
                )
        
        
        self.backbone = TransformerBackbone(attn_cfg=attn_cfg,depth=config.depth,mlp_ratio=config.mlp_ratio,dropout=config.dropout)
        self.patch_proj = PatchProj(d_model=config.d_model,patch_dim=config.patch_dim)


    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: (B, N, latent_dim) -> (B, C, H, W)
        latent_proj -> (+pos_embed if mha) -> backbone(..., rope_cache_2d=self.rope_cache_2d)
        -> patch_proj -> unpatchify
        
        """
        x = self.latent_proj(z)
        if  self.config.attention_type == "mha":
            x = x+self.pos_embed
        x = self.backbone(x)
        x = self.patch_proj(x)
        x = unpatchify(x,self.config.patch_size,out_channels=self.config.in_channels,h=self.config.image_size,w=self.config.image_size)
        return x


class VAE(nn.Module):
    """Wraps VAEEncoder + reparameterize + VAEDecoder. attention_type set via config."""

    def __init__(self, config: VAEConfig):
        super().__init__()
        self.cfg = config
        self.encoder = VAEEncoder(config)
        self.decoder = VAEDecoder(config)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """z = mu + eps * std, eps ~ N(0,1)."""
        eps = torch.randn_like(logvar)
        std = torch.exp(0.5 * logvar)
        return mu + eps * std

    def forward(self, x: torch.Tensor):
        """Returns: recon, mu, logvar."""
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)

        return {
            "recon": self.decoder(z),
            "mu": mu,
            "logvar": logvar
        }

# VAE Variants

VAE_CONFIGS = {

    "T": {
        "d_model": 128,
        "depth": 4,
        "n_heads": 4,
    },

    "S": {
        "d_model": 192,
        "depth": 6,
        "n_heads": 6,
    },

    "B": {
        "d_model": 256,
        "depth": 6,
        "n_heads": 8,
    },

    "L": {
        "d_model": 384,
        "depth": 12,
        "n_heads": 12,
    },

    "XL": {
        "d_model": 512,
        "depth": 16,
        "n_heads": 16,
    },

    "H": {
        "d_model": 768,
        "depth": 24,
        "n_heads": 24,
    },

    "G": {
        "d_model": 1024,
        "depth": 32,
        "n_heads": 32,
    },
}

# Build VAE

def build_vae(cfg):
    model_cfg = cfg["model"]

    if "d_model" in model_cfg:
        vae_cfg = model_cfg

        d_model = vae_cfg["d_model"]
        depth = vae_cfg["depth"]
        n_heads = vae_cfg["n_heads"]

    else:
        vae_cfg = model_cfg["vae"]
        variant = model_cfg["variant"]

        if variant not in VAE_CONFIGS:
            raise ValueError(f"Unknown VAE variant {variant}")

        variant_cfg = VAE_CONFIGS[variant]

        d_model = variant_cfg["d_model"]
        depth = variant_cfg["depth"]
        n_heads = variant_cfg["n_heads"]

    patch_size = vae_cfg["patch_size"]
    in_channels = vae_cfg["in_channels"]
    latent_dim = vae_cfg["latent_dim"]
    attention_type = vae_cfg["attention_type"]

    mlp_ratio = vae_cfg.get("mlp_ratio", 4.0)
    dropout = vae_cfg.get("dropout", 0.0)
    bias = vae_cfg.get("bias", True)

    config = VAEConfig(
        image_size=cfg["data"]["image_size"],
        patch_size=patch_size,
        in_channels=in_channels,
        d_model=d_model,
        depth=depth,
        n_heads=n_heads,
        latent_dim=latent_dim,
        attention_type=attention_type,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
        bias=bias,
    )

    return VAE(config)
