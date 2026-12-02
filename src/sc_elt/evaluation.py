"""Evaluators run periodically during training. Each returns an :class:`EvalResult`."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torchvision.utils as vutils
from torch.utils.data import DataLoader

from .data import extract_images
from .diffusion import Sampler
from .inference import ImageGenerator
from .models import VAE
from .utils import denormalize, sample_labels


@dataclass
class EvalResult:
    metrics: dict[str, float]
    images: dict[str, torch.Tensor] = field(default_factory=dict)


def build_fid_metric(device, reset_real_features: bool = True):
    from torchmetrics.image.fid import FrechetInceptionDistance

    return FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=reset_real_features).to(device)


def reconstruction_grid(originals: torch.Tensor, reconstructions: torch.Tensor) -> torch.Tensor:
    """Top row: originals, bottom row: reconstructions (inputs in [-1, 1])."""
    both = torch.cat([originals, reconstructions], dim=0)
    return vutils.make_grid(both, nrow=len(originals), normalize=True, value_range=(-1, 1))


class Evaluator(ABC):
    """Computes metrics for the model passed in (the trainer passes the EMA weights)."""

    @abstractmethod
    def evaluate(self, model: nn.Module) -> EvalResult: ...


class ReconstructionEvaluator(Evaluator):
    """Pixel MSE of VAE reconstructions over a split, plus a grid of the first images."""

    def __init__(self, loader: DataLoader, device, num_images: int = 8):
        self.loader, self.device, self.num_images = loader, device, num_images

    @torch.no_grad()
    def evaluate(self, model: VAE) -> EvalResult:
        sq_err, count, shown = 0.0, 0, None
        for batch in self.loader:
            images = extract_images(batch).to(self.device, non_blocking=True)
            recon = model(images)["recon"]
            sq_err += (images - recon).pow(2).mean(dim=(1, 2, 3)).sum().item()
            count += images.shape[0]
            if shown is None:
                shown = (images[: self.num_images].cpu(), recon[: self.num_images].cpu())
        return EvalResult({"reconstruction_mse": sq_err / count}, {"reconstruction": reconstruction_grid(*shown)})


class ReconstructionFIDEvaluator(Evaluator):
    """FID between real images and their own VAE reconstructions (reconstruction fidelity)."""

    def __init__(self, loader: DataLoader, device, num_samples: int):
        self.loader, self.device, self.num_samples = loader, device, num_samples
        self.metric = build_fid_metric(device)

    @torch.no_grad()
    def evaluate(self, model: VAE) -> EvalResult:
        self.metric.reset()
        seen = 0
        for batch in self.loader:
            images = extract_images(batch).to(self.device)[: self.num_samples - seen]
            self.metric.update(denormalize(images), real=True)
            self.metric.update(denormalize(model(images)["recon"]), real=False)
            seen += images.shape[0]
            if seen >= self.num_samples:
                break
        return EvalResult({"fid": self.metric.compute().item()})


class GenerationFIDEvaluator(Evaluator):
    """FID between a real split and images generated from noise with random class labels."""

    def __init__(
        self,
        real_loader: DataLoader,
        vae: VAE,
        sampler: Sampler,
        scaling_factor: float,
        device,
        num_samples: int = 1000,
        batch_size: int = 64,
        num_steps: int = 50,
        guidance_scale: float = 1.0,
    ):
        self.real_loader, self.vae, self.sampler, self.scaling_factor = real_loader, vae, sampler, scaling_factor
        self.device, self.num_samples, self.batch_size = device, num_samples, batch_size
        self.num_steps, self.guidance_scale = num_steps, guidance_scale
        self.metric = build_fid_metric(device, reset_real_features=False)
        self._real_done = False

    @torch.no_grad()
    def _add_real_images(self):
        for batch in self.real_loader:
            self.metric.update(denormalize(extract_images(batch).to(self.device)), real=True)
        self._real_done = True

    @torch.no_grad()
    def evaluate(self, model: nn.Module) -> EvalResult:
        if not self._real_done:
            self._add_real_images()
        self.metric.reset()  # keeps the real statistics
        generator = ImageGenerator(model, self.vae, self.sampler, self.scaling_factor)
        done = 0
        while done < self.num_samples:
            n = min(self.batch_size, self.num_samples - done)
            labels = sample_labels(model.effective_num_classes, n, self.device)
            images = generator.generate(n, labels, self.num_steps, self.guidance_scale, device=self.device)
            self.metric.update(images, real=False)
            done += n
        return EvalResult({"fid": self.metric.compute().item()})
