"""Training checkpoints: save, load, resume and optional upload to W&B.

Format (a dict saved with ``torch.save``)::

    epoch           training step the checkpoint was taken at (key name kept for old checkpoints)
    model           model state_dict
    ema             EMA shadow parameters {name: tensor}
    optimizer       optimizer state_dict
    scheduler       LR scheduler state_dict
    config          the full merged config
    scaling_factor  latent scaling factor (diffusion stages only)
"""

import glob
import os
import re

import torch
import wandb


def save_checkpoint(
    path: str, model_state: dict, step: int, cfg: dict, optimizer=None, scheduler=None, ema_shadow=None, extras=None
):
    checkpoint = {"epoch": step, "model": model_state, "config": cfg, **(extras or {})}
    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()
    if ema_shadow is not None:
        checkpoint["ema"] = ema_shadow
    torch.save(checkpoint, path)


def load_checkpoint(path: str, model, optimizer=None, scheduler=None, ema=None, device="cpu") -> int:
    """Restore training state in place; returns the step the checkpoint was taken at."""
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if ema is not None and "ema" in checkpoint:
        ema.shadow = checkpoint["ema"]
    return checkpoint["epoch"]


def find_latest_checkpoint(directory: str) -> str | None:
    """Most recent periodic checkpoint (``*_<step>.pt``) anywhere under ``directory``."""
    candidates = [
        p for p in glob.glob(os.path.join(directory, "**", "*.pt"), recursive=True) if re.search(r"_\d+\.pt$", p)
    ]
    return max(candidates, key=os.path.getmtime, default=None)


def resolve_resume_path(cfg) -> str | None:
    resume = cfg["train"].get("resume")
    if resume == "latest":
        resume = find_latest_checkpoint(cfg["train"].get("checkpoints_dir", "checkpoints"))
        if resume is None:
            print("No checkpoint found, starting from step 0")
    return resume


def upload_to_wandb(path: str, step: int) -> None:
    if wandb.run is None:
        return
    artifact = wandb.Artifact(name=os.path.splitext(os.path.basename(path))[0], type="model")
    artifact.add_file(path)
    wandb.log_artifact(artifact, aliases=["latest", f"step-{step}"])


def wants_upload(cfg, kind: str, step: int = 0) -> bool:
    """``kind`` is ``periodic``, ``best`` or ``final``; controlled by the ``wandb_checkpoint`` block."""
    wcfg = cfg.get("wandb_checkpoint", {})
    if not wcfg.get("enabled", False):
        return False
    if kind == "periodic":
        return step % wcfg.get("every", 10000) == 0
    return wcfg.get(f"upload_{kind}", True)
