"""Gaussian diffusion: noise schedules, the forward (noising) process and the posterior."""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from ..registry import Registry


@dataclass
class DiffusionConfig:
    timestep: int
    schedule: str
    beta_start: float = 1e-4
    beta_end: float = 0.02
    cosine_s: float = 0.008
    learn_sigma: bool = True


BETA_SCHEDULES = Registry("beta schedule")


@BETA_SCHEDULES.register("linear")
def linear_betas(cfg: DiffusionConfig) -> torch.Tensor:
    if cfg.beta_start >= cfg.beta_end:
        raise ValueError(f"beta_start ({cfg.beta_start}) must be smaller than beta_end ({cfg.beta_end})")
    return torch.linspace(cfg.beta_start, cfg.beta_end, cfg.timestep)


@BETA_SCHEDULES.register("cosine")
def cosine_betas(cfg: DiffusionConfig) -> torch.Tensor:
    """Nichol & Dhariwal (2021) cosine schedule."""
    steps = torch.arange(cfg.timestep + 1, dtype=torch.float32)
    x = (steps / cfg.timestep + cfg.cosine_s) / (1 + cfg.cosine_s)
    alphas_cumprod = torch.cos(x * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    return torch.clamp(1 - alphas_cumprod[1:] / alphas_cumprod[:-1], 1e-5, 0.999)


def extract(buffer: torch.Tensor, t: torch.Tensor, x_shape) -> torch.Tensor:
    """Gather ``buffer[t]`` and reshape to broadcast against a tensor of shape ``x_shape``."""
    return buffer[t].reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


class GaussianDiffusion(nn.Module):
    """Holds the schedule buffers and the closed-form quantities used by training and samplers."""

    def __init__(self, cfg: DiffusionConfig):
        super().__init__()
        self.config = cfg
        betas = BETA_SCHEDULES.build(cfg.schedule, cfg)
        if not (betas.ndim == 1 and torch.all((betas > 0) & (betas < 1))):
            raise ValueError("betas must be a 1D tensor in (0, 1)")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        buffers = {
            "betas": betas,
            "alphas": alphas,
            "alphas_cumprod": alphas_cumprod,
            "alphas_cumprod_prev": alphas_cumprod_prev,
            "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod),
            "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod),
            "posterior_variance": posterior_variance,
            "posterior_mean_coef1": betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
            "posterior_mean_coef2": (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
            "log_betas": torch.log(betas),
            "posterior_log_variance_clipped": torch.log(torch.cat([posterior_variance[1:2], posterior_variance[1:]])),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value)

    @property
    def num_timesteps(self) -> int:
        return self.config.timestep

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Sample x_t ~ q(x_t | x_0)."""
        return (
            extract(self.sqrt_alphas_cumprod, t, x0.shape) * x0
            + extract(self.sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise
        )

    def add_noise(self, x0: torch.Tensor):
        """Draw a uniform timestep and Gaussian noise per sample; returns (x_t, t, noise)."""
        t = torch.randint(0, self.num_timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        return self.q_sample(x0, t, noise), t, noise

    def predict_x0(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        return (x_t - extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape) * eps) / extract(
            self.sqrt_alphas_cumprod, t, x_t.shape
        )

    def posterior(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor, var: torch.Tensor | None = None):
        """Mean and variance of p(x_{t-1} | x_t). Uses the learned variance when available."""
        x0 = self.predict_x0(x_t, t, eps)
        mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x0
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        if self.config.learn_sigma and var is not None:
            frac = (var + 1) / 2
            log_var = frac * extract(self.log_betas, t, x_t.shape) + (1 - frac) * extract(
                self.posterior_log_variance_clipped, t, x_t.shape
            )
            return mean, torch.exp(log_var)
        return mean, extract(self.posterior_variance, t, x_t.shape)


def build_diffusion(cfg) -> GaussianDiffusion:
    return GaussianDiffusion(DiffusionConfig(**cfg["diffusion"]))
