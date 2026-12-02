"""Small shared helpers: seeding, freezing, EMA, image (de)normalisation, labels, latent scale."""

import glob
import os
import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def freeze_model(model: nn.Module) -> nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """[0, 1] -> [-1, 1]"""
    return x * 2.0 - 1.0


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> [0, 1], clamped."""
    return ((x + 1) / 2).clamp(0, 1)


def sample_labels(num_classes: int | None, n: int, device, mode: str = "random") -> torch.Tensor | None:
    """Class labels for generation: ``random`` (uniform), ``cycle`` (0, 1, 2, ...) or ``none``."""
    if num_classes is None or mode == "none":
        return None
    if mode == "cycle":
        return torch.arange(n, device=device) % num_classes
    return torch.randint(0, num_classes, (n,), device=device)


class EMA:
    """Exponential moving average of the trainable parameters.

    The decay is warmed up as min(decay, (1 + step) / (10 + step)).
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module, step: int | None = None) -> None:
        decay = self.decay if step is None else min(self.decay, (1 + step) / (10 + step))
        for name, p in model.named_parameters():
            if name in self.shadow:
                shadow = self.shadow[name] = self.shadow[name].to(p.device)
                shadow.mul_(decay).add_(p.detach(), alpha=1 - decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.copy_(self.shadow[name])

    @contextmanager
    def averaged(self, model: nn.Module):
        """Temporarily swap the EMA weights into ``model``."""
        backup = {n: p.detach().clone() for n, p in model.named_parameters() if n in self.shadow}
        self.copy_to(model)
        try:
            yield model
        finally:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in backup:
                        p.copy_(backup[name])


class InfiniteDataLoader:
    """Iterates over a DataLoader forever, starting a new epoch when one ends."""

    def __init__(self, loader):
        self.loader = loader
        self.iterator = iter(loader)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)


def compute_latent_scaling_factor(cache_dir: str) -> float:
    """1 / RMS of all cached latents, so that scaled latents have unit second moment."""
    files = sorted(glob.glob(os.path.join(cache_dir, "chunk_*.pt")))
    if not files:
        raise FileNotFoundError(f"No latent cache found in {cache_dir}")
    total, sum_sq = 0, 0.0
    for f in files:
        latents = torch.load(f, map_location="cpu", weights_only=True)["latents"]
        sum_sq += latents.double().pow(2).sum().item()
        total += latents.numel()
    return 1.0 / (sum_sq / total) ** 0.5
