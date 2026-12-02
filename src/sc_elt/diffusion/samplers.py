"""Reverse-process samplers and model wrappers used at inference time.

Every sampler and wrapper talks to models through the same interface,
``model(z, t, y) -> DiTOutput``, so guidance and loop counts are composed by wrapping.
"""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from ..models.dit import DiTOutput
from ..registry import Registry
from .gaussian import GaussianDiffusion, extract

SAMPLERS = Registry("sampler")


class Sampler(ABC):
    """Runs the reverse process from pure noise; subclasses define the timesteps and one update."""

    def __init__(self, diffusion: GaussianDiffusion, eta: float = 0.0):
        self.diffusion = diffusion
        self.eta = eta

    @abstractmethod
    def timesteps(self, num_steps: int, device) -> torch.Tensor:
        """Decreasing integer timesteps to visit."""

    @abstractmethod
    def step(self, x: torch.Tensor, t: torch.Tensor, t_prev: torch.Tensor, out: DiTOutput) -> torch.Tensor:
        """One update x_t -> x_{t_prev}."""

    @torch.no_grad()
    def sample(self, model, shape, y=None, num_steps: int = 50, device=None) -> torch.Tensor:
        device = device or self.diffusion.betas.device
        x = torch.randn(shape, device=device)
        timesteps = self.timesteps(num_steps, device)
        for i, t in enumerate(timesteps):
            t_batch = torch.full((shape[0],), int(t), device=device, dtype=torch.long)
            t_prev = int(timesteps[i + 1]) if i + 1 < len(timesteps) else 0
            t_prev_batch = torch.full_like(t_batch, t_prev)
            x = self.step(x, t_batch, t_prev_batch, model(x, t_batch, y))
        return x


@SAMPLERS.register("ddpm")
class DDPMSampler(Sampler):
    """Ancestral sampling over all T timesteps (``num_steps`` and ``eta`` are ignored)."""

    def timesteps(self, num_steps, device):
        return torch.arange(self.diffusion.num_timesteps - 1, -1, -1, device=device)

    def step(self, x, t, t_prev, out):
        mean, var = self.diffusion.posterior(x, t, out.eps, out.var)
        noise = torch.randn_like(x)
        nonzero = (t != 0).float().reshape(-1, *((1,) * (x.ndim - 1)))
        return mean + nonzero * torch.sqrt(var) * noise


@SAMPLERS.register("ddim")
class DDIMSampler(Sampler):
    """DDIM (Song et al., 2021); ``eta = 0`` is deterministic, ``eta = 1`` matches DDPM noise."""

    def timesteps(self, num_steps, device):
        return torch.linspace(self.diffusion.num_timesteps - 1, 0, num_steps, device=device).long()

    def step(self, x, t, t_prev, out):
        d = self.diffusion
        a_t = extract(d.alphas_cumprod, t, x.shape)
        a_prev = extract(d.alphas_cumprod, t_prev, x.shape)
        x0 = d.predict_x0(x, t, out.eps)

        sigma = (
            self.eta * torch.sqrt((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev))
            if self.eta > 0
            else torch.zeros_like(a_t)
        )
        x_prev = torch.sqrt(a_prev) * x0 + torch.sqrt(torch.clamp(1 - a_prev - sigma**2, min=0.0)) * out.eps
        if self.eta > 0:
            nonzero = (t != 0).float().reshape(-1, *((1,) * (x.ndim - 1)))
            x_prev = x_prev + nonzero * sigma * torch.randn_like(x)
        return x_prev


def build_sampler(name: str, diffusion: GaussianDiffusion, eta: float = 0.0) -> Sampler:
    return SAMPLERS.build(name, diffusion, eta=eta)


# ---------------------------------------------------------------------------
# Model wrappers (decorators exposing the same forward(z, t, y) interface)
# ---------------------------------------------------------------------------


class ClassifierFreeGuidance(nn.Module):
    """eps = eps_uncond + scale * (eps_cond - eps_uncond). Costs two model calls per step."""

    def __init__(self, model: nn.Module, scale: float):
        super().__init__()
        self.model = model
        self.scale = scale

    def forward(self, z, t, y=None) -> DiTOutput:
        cond = self.model(z, t, y)
        uncond = self.model(z, t, None)
        return DiTOutput(eps=uncond.eps + self.scale * (cond.eps - uncond.eps), var=cond.var)


class FixedLoops(nn.Module):
    """Runs a Looped-DiT with a fixed number of backbone passes."""

    def __init__(self, model: nn.Module, loops: int):
        super().__init__()
        self.model = model
        self.loops = loops

    def forward(self, z, t, y=None) -> DiTOutput:
        return self.model(z, t, y, loops=self.loops)
