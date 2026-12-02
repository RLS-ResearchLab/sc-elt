import os

import pytest
import torch

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

DIFFUSION = {
    "timestep": 1000,
    "schedule": "linear",
    "beta_start": 1e-4,
    "beta_end": 0.02,
    "cosine_s": 0.008,
    "learn_sigma": False,
}


def tiny_dit_cfg(name="looped_dit", attention="rope", grid=4, latent_dim=4, num_classes=10, **dit):
    variant = "Looped-DiT-Tiny" if name == "looped_dit" else "DiT-Tiny"
    block = {
        "latent_dim": latent_dim,
        "mlp_ratio": 2.0,
        "grid_h": grid,
        "grid_w": grid,
        "num_classes": num_classes,
        "cfg_dropout": 0.0,
        "dropout": 0.0,
        **dit,
    }
    return {
        "model": {"name": name, "variant": variant, "attention": {"type": attention}, "dit": block},
        "diffusion": dict(DIFFUSION),
    }


def tiny_vae_cfg(attention="rope", image_size=32):
    vae = {"patch_size": 8, "in_channels": 3, "latent_dim": 4, "attention_type": attention}
    return {"model": {"name": "vae", "variant": "T", "vae": vae}, "data": {"image_size": image_size}}


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
