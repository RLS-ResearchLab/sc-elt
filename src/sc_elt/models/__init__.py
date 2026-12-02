"""Model registry: ``build_model(cfg)`` dispatches on ``cfg["model"]["name"]``."""

from .dit import DIT_CONFIGS, LOOPED_DIT_CONFIGS, REPA, DiT, LoopedDiT, build_dit, build_looped_dit
from .vae import VAE, VAE_CONFIGS, build_vae

MODEL_BUILDERS = {
    "vae": build_vae,
    "dit": build_dit,
    "looped_dit": build_looped_dit,
}


def build_model(cfg):
    name = cfg["model"]["name"]
    if name not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model type '{name}', expected one of {list(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[name](cfg)


__all__ = [
    "DIT_CONFIGS",
    "LOOPED_DIT_CONFIGS",
    "MODEL_BUILDERS",
    "REPA",
    "VAE",
    "VAE_CONFIGS",
    "DiT",
    "LoopedDiT",
    "build_dit",
    "build_looped_dit",
    "build_model",
    "build_vae",
]
