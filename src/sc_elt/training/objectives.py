"""Training objectives: each computes the loss dictionary of one batch.

The returned dict always contains ``loss`` (the value that is back-propagated) and may contain
other entries that are only logged.

    Objective
    ├── VAEObjective          reconstruction + beta * KL + LPIPS
    └── DiffusionObjective    MSE between predicted and true noise
        └── ILSDObjective     + lambda(step) * sum_k distill(eps_k, stop_grad(eps_L))
"""

import random
from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from ..data import extract_images
from ..diffusion import GaussianDiffusion
from ..losses import REGRESSION_LOSSES, VAELoss
from ..models import DiTOutput
from ..registry import Registry


class Objective(ABC):
    @abstractmethod
    def __call__(self, model: nn.Module, batch, step: int) -> dict[str, torch.Tensor]: ...


class VAEObjective(Objective):
    def __init__(self, loss: VAELoss):
        self.loss = loss

    def __call__(self, model, batch, step):
        images = extract_images(batch)
        out = model(images)
        return self.loss(out["recon"], images, out["mu"], out["logvar"])


class DiffusionObjective(Objective):
    """Noise-prediction loss on cached latents (template method: ``predict`` and ``losses`` are the hooks)."""

    def __init__(self, diffusion: GaussianDiffusion, scaling_factor: float, loss: str = "mse"):
        self.diffusion = diffusion
        self.scaling_factor = scaling_factor
        self.loss_fn = REGRESSION_LOSSES.get(loss)

    def __call__(self, model, batch, step):
        latents, labels = (batch[0], batch[1]) if isinstance(batch, (tuple, list)) else (batch, None)
        x_t, t, noise = self.diffusion.add_noise(latents * self.scaling_factor)
        return self.losses(self.predict(model, x_t, t, labels), noise, step)

    def predict(self, model, x_t, t, labels) -> DiTOutput:
        return model(x_t, t, labels)

    def losses(self, out: DiTOutput, noise: torch.Tensor, step: int) -> dict[str, torch.Tensor]:
        return {"loss": self.loss_fn(out.eps, noise)}


# ---------------------------------------------------------------------------
# Inter-loop self-distillation (ILSD)
# ---------------------------------------------------------------------------

LOOP_STRATEGIES = Registry("ILSD loop strategy")
ILSD_WEIGHTS = Registry("ILSD weight schedule")


@LOOP_STRATEGIES.register("fixed")
class FixedLoopStrategy:
    """Always distil the same intermediate loops, e.g. {1, 2, 3}."""

    def __init__(self, elt_cfg, loop_steps: int):
        self.loops = {int(k) for k in elt_cfg["intermediate_loops"]} - {loop_steps}

    def __call__(self) -> set[int]:
        return self.loops


@LOOP_STRATEGIES.register("random")
class RandomLoopStrategy:
    """Distil one intermediate loop drawn uniformly from [l_min, loop_steps - 1] at every step."""

    def __init__(self, elt_cfg, loop_steps: int):
        self.l_min, self.l_max = int(elt_cfg["l_min"]), loop_steps - 1
        if self.l_max < self.l_min:
            raise ValueError(f"l_min={self.l_min} leaves no intermediate loop for loop_steps={loop_steps}")

    def __call__(self) -> set[int]:
        return {random.randint(self.l_min, self.l_max)}


@ILSD_WEIGHTS.register("constant")
def constant_weight(lam: float, schedule_cfg, total_steps: int):
    return lambda step: lam


@ILSD_WEIGHTS.register("linear_warmup")
def linear_warmup_weight(lam: float, schedule_cfg, total_steps: int):
    warmup = int(schedule_cfg["warmup_ratio"] * total_steps)
    return lambda step: lam if step >= warmup else lam * step / warmup


class ILSDObjective(DiffusionObjective):
    """Diffusion loss on the final loop, plus distillation of intermediate loops towards it.

    The final loop's prediction is the teacher (gradient stopped); intermediate loops are students.
    """

    def __init__(self, diffusion, scaling_factor, loss, loop_steps: int, elt_cfg, total_steps: int):
        super().__init__(diffusion, scaling_factor, loss)
        distill = elt_cfg["distillation"]
        self.choose_loops = LOOP_STRATEGIES.build(elt_cfg["strategy"], elt_cfg, loop_steps)
        self.distill_fn = REGRESSION_LOSSES.get(distill["type"])
        self.weight = ILSD_WEIGHTS.build(
            distill["schedule"]["name"], distill["lambda"], distill["schedule"], total_steps
        )

    def predict(self, model, x_t, t, labels) -> DiTOutput:
        return model(x_t, t, labels, readout=self.choose_loops())

    def losses(self, out, noise, step):
        losses = super().losses(out, noise, step)
        teacher = out.eps.detach()
        distill = sum(
            (self.distill_fn(student, teacher) for student in out.intermediate.values()), out.eps.new_zeros(())
        )
        losses["elt"] = distill
        losses["loss"] = losses["loss"] + self.weight(step) * distill
        return losses
