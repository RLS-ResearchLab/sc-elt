"""Loss functions: VAE objective, diffusion regression, distillation losses and REPA alignment."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import Registry

REGRESSION_LOSSES = Registry("regression loss")
REGRESSION_LOSSES.register("mse")(F.mse_loss)
REGRESSION_LOSSES.register("l1")(F.l1_loss)
REGRESSION_LOSSES.register("smooth_l1")(F.smooth_l1_loss)


def kl_to_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x) || N(0, I)), summed over latent channels and averaged over tokens and batch."""
    return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(dim=-1).mean()


class LPIPSLoss(nn.Module):
    """Frozen VGG LPIPS perceptual distance."""

    def __init__(self):
        super().__init__()
        import lpips  # imported lazily: it downloads weights on first use

        self.model = lpips.LPIPS(net="vgg").eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.model(x, y).mean()


class VAELoss(nn.Module):
    """L = reconstruction + beta * KL + lpips_weight * LPIPS."""

    def __init__(self, beta: float = 1e-6, lpips_weight: float = 0.0, reconstruction: str = "mse"):
        super().__init__()
        self.reconstruction = REGRESSION_LOSSES.get(reconstruction)
        self.beta = beta
        self.lpips_weight = lpips_weight
        self.lpips = LPIPSLoss() if lpips_weight > 0 else None

    def forward(self, recon, target, mu, logvar) -> dict[str, torch.Tensor]:
        reconstruction = self.reconstruction(recon, target)
        kl = kl_to_standard_normal(mu, logvar)
        perceptual = self.lpips(recon, target) if self.lpips is not None else recon.new_zeros(())
        total = reconstruction + self.beta * kl + self.lpips_weight * perceptual
        return {"loss": total, "reconstruction": reconstruction, "kl": kl, "lpips": perceptual}


class REPALoss(nn.Module):
    """REPA (Yu et al., 2024): align projected DiT features with a frozen encoder's features
    through negative cosine similarity. Not wired into training yet (needs cached target features).
    """

    def __init__(self, dit_dim: int, repr_dim: int):
        super().__init__()
        self.proj = nn.Linear(dit_dim, repr_dim)

    def forward(self, dit_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.proj(dit_features), dim=-1)
        return 1 - (z * F.normalize(target_features, dim=-1)).sum(-1).mean()
