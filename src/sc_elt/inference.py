"""Inference: turn a trained denoiser into images, and load trained checkpoints.

``ImageGenerator`` is the single place where latents are sampled and decoded. It is used by
training-time sampling, FID evaluation, ``scripts/generate.py`` and ``scripts/eval_loop_counts.py``.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from .diffusion import ClassifierFreeGuidance, FixedLoops, GaussianDiffusion, Sampler, build_diffusion, build_sampler
from .models import VAE, build_model
from .utils import compute_latent_scaling_factor, denormalize, freeze_model


class ImageGenerator:
    """Sample latents with a diffusion sampler and decode them with the VAE."""

    def __init__(self, model: nn.Module, vae: VAE, sampler: Sampler, scaling_factor: float):
        self.model = model
        self.vae = vae
        self.sampler = sampler
        self.scaling_factor = scaling_factor

    @torch.no_grad()
    def generate(
        self,
        n: int,
        labels: torch.Tensor | None = None,
        num_steps: int = 50,
        guidance_scale: float = 1.0,
        loops: int | None = None,
        device=None,
    ) -> torch.Tensor:
        """Returns ``n`` images in [0, 1]. ``loops`` sets the backbone passes of a Looped-DiT."""
        net = self.model if loops is None else FixedLoops(self.model, loops)
        if guidance_scale != 1.0:
            net = ClassifierFreeGuidance(net, guidance_scale)
        latents = self.sampler.sample(net, (n, *self.model.latent_shape), y=labels, num_steps=num_steps, device=device)
        return denormalize(self.vae.decoder(latents / self.scaling_factor))


def nfe_backbone(num_steps: int, loops: int, guidance_scale: float) -> int:
    """Backbone passes for one image: DDIM steps x loops x (2 with guidance, else 1)."""
    return num_steps * loops * (1 if guidance_scale == 1.0 else 2)


def build_vae_from_checkpoint(path: str, device="cpu") -> VAE:
    """Load a trained VAE (frozen, eval mode) from a training checkpoint."""
    checkpoint = torch.load(path, map_location=device)
    vae = build_model(checkpoint["config"])
    vae.load_state_dict(checkpoint["model"])
    return freeze_model(vae.to(device))


@dataclass
class TrainedModel:
    model: nn.Module
    vae: VAE
    diffusion: GaussianDiffusion
    cfg: dict
    step: int
    scaling_factor: float

    def generator(self, sampler: str = "ddim", eta: float = 0.0) -> ImageGenerator:
        return ImageGenerator(self.model, self.vae, build_sampler(sampler, self.diffusion, eta), self.scaling_factor)


def load_trained_model(
    path: str,
    device,
    use_ema: bool = True,
    vae_checkpoint: str | None = None,
    scaling_factor: float | None = None,
) -> TrainedModel:
    """Load a DiT / Looped-DiT checkpoint with its VAE, diffusion process and latent scale.

    The latent scaling factor is taken from, in order: the ``scaling_factor`` argument, the
    checkpoint, or recomputed from the training latent cache named in the checkpoint config.
    """
    checkpoint = torch.load(path, map_location=device)
    cfg = checkpoint["config"]

    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"])
    if use_ema and checkpoint.get("ema"):
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in checkpoint["ema"]:
                    p.copy_(checkpoint["ema"][name])
    freeze_model(model.to(device))

    if scaling_factor is None:
        scaling_factor = checkpoint.get("scaling_factor")
    if scaling_factor is None:
        scaling_factor = compute_latent_scaling_factor(cfg["data"]["latent_cache_path_train"])

    return TrainedModel(
        model=model,
        vae=build_vae_from_checkpoint(vae_checkpoint or cfg["vae"]["checkpoint"], device),
        diffusion=build_diffusion(cfg).to(device),
        cfg=cfg,
        step=checkpoint["epoch"],
        scaling_factor=float(scaling_factor),
    )
