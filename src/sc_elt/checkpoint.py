"""Checkpoint save / load / resume, W&B checkpoint upload, and VAE loading."""

import os

import torch
import wandb

from .models import build_model
from .utils import freeze_model


def maybe_resume(
    cfg,
    model,
    optimizer=None,
    scheduler=None,
    ema=None,
    device="cpu",
):
    resume = cfg["train"].get("resume")

    if resume is None:
        return 0

    if resume == "latest":
        checkpoint_dir = cfg["train"].get(
            "checkpoints_dir",
            "checkpoints",
        )
        resume = get_latest_checkpoint(checkpoint_dir)

        if resume is None:
            print("No checkpoint found, starting from step 0")
            return 0

    step = load_checkpoint(
        resume,
        model,
        optimizer,
        scheduler=scheduler,
        ema=ema,
        device=device,
    )

    print(f"Resumed from {resume} (step {step})")
    return step


def get_latest_checkpoint(directory):
    if not os.path.exists(directory):
        return None

    checkpoints = []

    for filename in os.listdir(directory):
        if not filename.endswith(".pt"):
            continue

        try:
            step = int(
                filename.split("_")[-1].replace(".pt", "")
            )
            checkpoints.append((step, filename))
        except ValueError:
            continue

    if not checkpoints:
        return None

    checkpoints.sort(key=lambda x: x[0])

    return os.path.join(
        directory,
        checkpoints[-1][1],
    )


def upload_checkpoint_to_wandb(path, artifact_name, aliases=None):
    if wandb.run is None:
        return

    artifact = wandb.Artifact(
        name=artifact_name,
        type="model",
    )

    artifact.add_file(path)
    wandb.log_artifact(
        artifact,
        aliases=aliases or [],
    )

def save_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    ema=None,
    epoch=0,
    cfg=None,
    scaling_factor=None,
    upload_to_wandb=False,
):
    checkpoint = {
        "epoch": epoch,
        "model": model.state_dict(),
    }

    if optimizer is not None:
        checkpoint["optimizer"] = optimizer.state_dict()

    if scheduler is not None:
        checkpoint["scheduler"] = scheduler.state_dict()

    if scaler is not None:
        checkpoint["scaler"] = scaler.state_dict()

    if ema is not None:
        checkpoint["ema"] = ema.shadow

    if cfg is not None:
        checkpoint["config"] = cfg

    if scaling_factor is not None:
        checkpoint["scaling_factor"] = scaling_factor

    torch.save(checkpoint, path)

    if upload_to_wandb and wandb.run is not None:
        artifact_name = os.path.splitext(
            os.path.basename(path)
        )[0]

        artifact = wandb.Artifact(
            name=artifact_name,
            type="model",
        )

        artifact.add_file(path)

        wandb.log_artifact(
            artifact,
            aliases=[
                "latest",
                f"step-{epoch}",
            ],
        )



def load_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    ema=None,
    device="cpu",
):
    checkpoint = torch.load(
        path,
        map_location=device,
    )

    model.load_state_dict(checkpoint["model"])

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])

    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])

    if ema is not None and "ema" in checkpoint:
        ema.shadow = checkpoint["ema"]

    return checkpoint["epoch"]


def should_upload_checkpoint(cfg, step):
    wandb_cfg = cfg.get("wandb_checkpoint", {})

    if not wandb_cfg.get("enabled", False):
        return False

    every = wandb_cfg.get("every", 10000)

    if every <= 0:
        raise ValueError(
            "wandb_checkpoint.every must be > 0"
        )

    return step % every == 0


def build_vae_from_checkpoint(path, device="cpu", freeze=True):
    checkpoint = torch.load(
        path,
        map_location=device,
    )

    cfg = checkpoint["config"]

    vae = build_model(cfg)
    vae.load_state_dict(checkpoint["model"])
    vae.to(device)
    vae.eval()

    if freeze:
        freeze_model(vae)

    return vae
