"""Optimizers and learning-rate schedules.

Schedules are expressed in **optimizer steps**: with gradient accumulation, one optimizer step
consumes ``gradient_accumulation_steps`` micro-batches, so the trainer passes
``total_steps / gradient_accumulation_steps`` here.
"""

import math

import torch

from ..registry import Registry

OPTIMIZERS = Registry("optimizer")
LR_SCHEDULES = Registry("lr schedule")


def build_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """No weight decay on biases, norms and other 1D parameters."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or "norm" in name.lower() else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


@OPTIMIZERS.register("adamw")
def adamw(params, cfg) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        params,
        lr=float(cfg["lr"]),
        betas=tuple(cfg.get("betas", (0.9, 0.999))),
        eps=float(cfg.get("eps", 1e-8)),
        fused=cfg.get("fused", torch.cuda.is_available()),
    )


@OPTIMIZERS.register("sgd")
def sgd(params, cfg) -> torch.optim.Optimizer:
    return torch.optim.SGD(params, lr=float(cfg["lr"]), momentum=float(cfg.get("momentum", 0.0)))


def build_optimizer(model: torch.nn.Module, cfg) -> torch.optim.Optimizer:
    optim_cfg = cfg["optimizer"]
    params = build_param_groups(model, optim_cfg["weight_decay"])
    return OPTIMIZERS.build(optim_cfg["name"], params, optim_cfg)


# Each schedule maps (total optimizer steps, scheduler config) to step -> LR multiplier.


@LR_SCHEDULES.register("constant")
def constant(total_steps: int, cfg):
    return lambda step: 1.0


@LR_SCHEDULES.register("linear_warmup_constant")
def linear_warmup_constant(total_steps: int, cfg):
    warmup = int(float(cfg.get("warmup_ratio", 0.0)) * total_steps)
    return lambda step: step / max(1, warmup) if step < warmup else 1.0


@LR_SCHEDULES.register("linear_warmup_cosine")
def linear_warmup_cosine(total_steps: int, cfg):
    warmup = int(float(cfg.get("warmup_ratio", 0.0)) * total_steps)
    min_ratio = float(cfg.get("min_lr_ratio", 0.0))

    def factor(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return factor


def build_scheduler(optimizer: torch.optim.Optimizer, cfg, total_optimizer_steps: int):
    sched_cfg = cfg["scheduler"]
    factor = LR_SCHEDULES.build(sched_cfg["name"], total_optimizer_steps, sched_cfg)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
