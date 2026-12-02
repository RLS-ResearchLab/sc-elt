"""Models. ``build_model(cfg)`` selects the builder registered under ``cfg["model"]["name"]``."""

from ..registry import Registry
from .dit import DiT, DiTOutput, LoopedDiT, build_dit, build_looped_dit
from .vae import VAE, build_vae

MODELS = Registry("model")
MODELS.register("vae")(build_vae)
MODELS.register("dit")(build_dit)
MODELS.register("looped_dit")(build_looped_dit)


def build_model(cfg):
    return MODELS.build(cfg["model"]["name"], cfg)


__all__ = ["MODELS", "VAE", "DiT", "DiTOutput", "LoopedDiT", "build_model"]
