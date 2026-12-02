"""General training utilities: seeding, run directories, accelerator, W&B logger,
EMA, infinite data loader, image (de)normalisation and the latent scaling factor.
"""

import glob
import os
import random

import numpy as np
import torch
import wandb


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_next_run_number(base_dir, run_name):
    if not os.path.exists(base_dir):
        return 1

    prefix = f"{run_name}_run"
    existing = [d for d in os.listdir(base_dir) if d.startswith(prefix)]

    run_nums = []
    for d in existing:
        suffix = d[len(prefix):]
        if suffix.isdigit():
            run_nums.append(int(suffix))

    return max(run_nums, default=0) + 1


def build_experiment_name(cfg):
    model = cfg["model"]["name"]
    dataset = cfg["data"]["name"]
    size = cfg["data"]["image_size"]
    return f"{model}_{dataset}_{size}"


def setup_environment(cfg):
    train_cfg = cfg["train"]

    torch.backends.cudnn.benchmark = train_cfg.get("benchmark", True)
    torch.backends.cudnn.deterministic = train_cfg.get("deterministic", False)

    allow_tf32 = train_cfg.get("allow_tf32", True)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    base_dir = train_cfg.get("checkpoints_dir", "checkpoints")
    experiment_name = build_experiment_name(cfg)

    run_number = train_cfg.get("run_number")
    if run_number is None:
        run_number = get_next_run_number(base_dir, experiment_name)

    checkpoint_dir = os.path.join(
        base_dir,
        f"{experiment_name}_run{run_number}",
    )
    os.makedirs(checkpoint_dir, exist_ok=True)

    cfg["run_number"] = run_number

    return checkpoint_dir


def build_accelerator(cfg):
    from accelerate import Accelerator

    train_cfg = cfg["train"]

    return Accelerator(
        mixed_precision=train_cfg.get("mixed_precision", "bf16"),
        gradient_accumulation_steps=train_cfg.get(
            "gradient_accumulation_steps",
            1,
        ),
    )


def build_logger(cfg, accelerator):
    """Initialize Weights & Biases on the main process."""
    if not accelerator.is_main_process:
        return

    project = f"elt-{cfg['model']['name']}"
    run_name = (
        f"{build_experiment_name(cfg)}:"
        f"{cfg['model']['variant']}:"
        f"run{cfg['run_number']}"
    )

    wandb.init(
        project=project,
        name=run_name,
        config=cfg,
    )


def count_parameters(model, trainable_only=False):
    if trainable_only:
        return sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )

    return sum(p.numel() for p in model.parameters())


def freeze_model(model):
    for param in model.parameters():
        param.requires_grad = False


class EMA:
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self, model, step=None):
        if step is not None:
            decay = min(
                self.decay,
                (1 + step) / (10 + step),
            )
        else:
            decay = self.decay

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            shadow = self.shadow[name]

            if shadow.device != param.device:
                shadow = shadow.to(param.device)
                self.shadow[name] = shadow

            shadow.mul_(decay)
            shadow.add_(param.data, alpha=1 - decay)

    def apply_shadow(self, model):
        backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

        return backup

    def restore(self, model, backup):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data.copy_(backup[name])


class InfiniteDataLoader:
    def __init__(self, dataloader):
        self.loader = dataloader
        self.iterator = iter(dataloader)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)


def denormalize(x):
    return ((x + 1) / 2).clamp(0, 1)


def sample_labels(
    num_classes,
    num_images,
    device,
    mode="random",
):
    if num_classes is None:
        return None

    if mode == "cycle":
        return torch.arange(
            num_images,
            device=device,
        ) % num_classes

    return torch.randint(
        0,
        num_classes,
        (num_images,),
        device=device,
    )


def compute_latent_scaling_factor(cfg, split="train"):
    files = sorted(glob.glob(
        os.path.join(cfg[f"latent_cache_path_{split}"], "chunk_*.pt")
    ))

    if not files:
        raise FileNotFoundError("No latent cache found.")

    total = 0
    sum_sq = 0.0

    for f in files:
        latents = torch.load(
            f,
            map_location="cpu",
            weights_only=True,
        )["latents"]

        sum_sq += latents.double().pow(2).sum().item()
        total += latents.numel()

    std = (sum_sq / total) ** 0.5
    return 1.0 / std
