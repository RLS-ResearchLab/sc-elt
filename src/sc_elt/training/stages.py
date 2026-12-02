"""Stages: everything that differs between model families, behind one interface.

A stage builds the model, the training data, the objective and the evaluators, and names the
metric that selects the best checkpoint. The :class:`~sc_elt.training.trainer.Trainer` only
talks to this interface. ``STAGES`` maps ``cfg["model"]["name"]`` to a stage class.

    Stage
    ├── VAEStage            "vae"         ViT-VAE on images
    └── DiTStage            "dit"         DiT on cached latents
        └── LoopedDiTStage  "looped_dit"  Looped-DiT, optionally with ILSD (elt.enabled)
"""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data import build_dataloader, build_latent_dataloader
from ..diffusion import build_diffusion, build_sampler
from ..evaluation import Evaluator, GenerationFIDEvaluator, ReconstructionEvaluator, ReconstructionFIDEvaluator
from ..inference import ImageGenerator, build_vae_from_checkpoint
from ..losses import VAELoss
from ..models import build_model
from ..registry import Registry
from ..utils import compute_latent_scaling_factor
from .objectives import DiffusionObjective, ILSDObjective, Objective, VAEObjective

STAGES = Registry("stage")


class Stage(ABC):
    #: "<evaluator>/<metric>" that selects the best checkpoint (lower is better)
    best_metric: str

    def __init__(self, cfg: dict, device: torch.device):
        self.cfg = cfg
        self.device = device

    def build_model(self) -> nn.Module:
        return build_model(self.cfg)

    @abstractmethod
    def build_train_loader(self) -> DataLoader: ...

    @abstractmethod
    def build_objective(self, model: nn.Module) -> Objective: ...

    @abstractmethod
    def build_evaluators(self) -> dict[str, Evaluator]: ...

    def sample_images(self, model: nn.Module) -> torch.Tensor | None:
        """Images to log during training, or None if the stage does not generate."""
        return None

    def checkpoint_extras(self) -> dict:
        """Extra entries stored in every checkpoint."""
        return {}


@STAGES.register("vae")
class VAEStage(Stage):
    best_metric = "reconstruction/reconstruction_mse"

    def build_train_loader(self):
        return build_dataloader(self.cfg["data"], split="train")

    def build_objective(self, model):
        return VAEObjective(VAELoss(**self.cfg["loss"]))

    def build_evaluators(self):
        eval_cfg = self.cfg["eval"]
        test_loader = build_dataloader(self.cfg["data"], split="test")
        evaluators = {}
        if eval_cfg["reconstruction"]["enabled"]:
            evaluators["reconstruction"] = ReconstructionEvaluator(
                test_loader, self.device, eval_cfg["reconstruction"]["num_images"]
            )
        if eval_cfg["fid"]["enabled"]:
            evaluators["fid"] = ReconstructionFIDEvaluator(test_loader, self.device, eval_cfg["fid"]["fid_num_samples"])
        return evaluators


@STAGES.register("dit")
class DiTStage(Stage):
    """Diffusion in the latent space of a frozen, pre-trained VAE."""

    best_metric = "fid/fid"

    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        self.vae = build_vae_from_checkpoint(cfg["vae"]["checkpoint"], device)
        self.diffusion = build_diffusion(cfg).to(device)
        self.scaling_factor = compute_latent_scaling_factor(cfg["data"]["latent_cache_path_train"])
        print(f"latent scaling factor: {self.scaling_factor:.6f}")

    @property
    def elt_enabled(self) -> bool:
        return self.cfg.get("elt", {}).get("enabled", False)

    def build_train_loader(self):
        return build_latent_dataloader(self.cfg["data"], split="train")

    def diffusion_objective(self) -> DiffusionObjective:
        return DiffusionObjective(self.diffusion, self.scaling_factor, self.cfg["loss"].get("diffusion", "mse"))

    def build_objective(self, model):
        if self.elt_enabled:
            raise ValueError("elt.enabled requires model.name: looped_dit")
        return self.diffusion_objective()

    def build_evaluators(self):
        fid = self.cfg["eval"]["fid"]
        if not fid["enabled"]:
            return {}
        return {
            "fid": GenerationFIDEvaluator(
                real_loader=build_dataloader(self.cfg["data"], split="test"),
                vae=self.vae,
                sampler=build_sampler("ddim", self.diffusion, fid.get("eta", 0.0)),
                scaling_factor=self.scaling_factor,
                device=self.device,
                num_samples=fid["fid_num_samples"],
                batch_size=fid.get("sample_batch_size", 64),
                num_steps=fid.get("ddim_steps", 50),
                guidance_scale=fid.get("guidance_scale", 1.0),
            )
        }

    def sample_images(self, model):
        opts = self.cfg["sampling"].get("diffusion") or {}
        sampler = build_sampler(opts.get("sampler", "ddim"), self.diffusion, opts.get("eta", 0.0))
        generator = ImageGenerator(model, self.vae, sampler, self.scaling_factor)
        return generator.generate(
            opts.get("num_images", 64),
            labels=None,  # unconditional (null class), as in the original training-time samples
            num_steps=opts.get("num_steps", 50),
            guidance_scale=opts.get("guidance_scale", 1.0),
            device=self.device,
        )

    def checkpoint_extras(self):
        return {"scaling_factor": self.scaling_factor}


@STAGES.register("looped_dit")
class LoopedDiTStage(DiTStage):
    """Looped-DiT; ``elt.enabled`` switches on inter-loop self-distillation."""

    def build_objective(self, model):
        if not self.elt_enabled:
            return self.diffusion_objective()
        return ILSDObjective(
            self.diffusion,
            self.scaling_factor,
            self.cfg["loss"].get("diffusion", "mse"),
            loop_steps=model.loop_steps,
            elt_cfg=self.cfg["elt"],
            total_steps=self.cfg["train"]["total_steps"],
        )


def build_stage(cfg, device) -> Stage:
    return STAGES.build(cfg["model"]["name"], cfg, device)
