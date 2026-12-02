"""Optimizer and learning-rate scheduler builders."""

import math

import torch


def build_param_groups(model, weight_decay):
    decay = []
    no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if param.ndim <= 1 or "norm" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)

    return [
        {
            "params": decay,
            "weight_decay": weight_decay,
        },
        {
            "params": no_decay,
            "weight_decay": 0.0,
        },
    ]


def build_adamw(params, optim_cfg):
    return torch.optim.AdamW(
        params,
        lr=float(optim_cfg["lr"]),
        betas=tuple(optim_cfg.get("betas", (0.9, 0.999))),
        eps=float(optim_cfg.get("eps", 1e-8)),
        fused=optim_cfg.get("fused", torch.cuda.is_available()),
    )


OPTIMIZER_BUILDERS = {
    "adamw": build_adamw,
}


def build_optimizer(model, cfg):
    optim_cfg = cfg["optimizer"]
    name = optim_cfg["name"]

    if name not in OPTIMIZER_BUILDERS:
        raise ValueError(
            f"Unknown optimizer '{name}', "
            f"expected one of {list(OPTIMIZER_BUILDERS)}"
        )

    params = build_param_groups(
        model,
        optim_cfg["weight_decay"],
    )

    return OPTIMIZER_BUILDERS[name](params, optim_cfg)


def build_constant_schedule(optimizer, cfg):
    return None


def build_linear_warmup_cosine_schedule(optimizer, cfg):
    total_steps = cfg["train"]["total_steps"]
    warmup_ratio = float(cfg["scheduler"].get("warmup_ratio", 0.0))
    warmup_steps = int(warmup_ratio * total_steps)
    min_lr_ratio = float(cfg["scheduler"].get("min_lr_ratio", 0.0))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)

        progress = (step - warmup_steps) / max(
            1,
            total_steps - warmup_steps,
        )
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))

        return min_lr_ratio + (1 - min_lr_ratio) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_linear_warmup_constant_schedule(optimizer, cfg):
    total_steps = cfg["train"]["total_steps"]
    warmup_ratio = float(cfg["scheduler"].get("warmup_ratio", 0.0))
    warmup_steps = int(warmup_ratio * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


SCHEDULER_BUILDERS = {
    "constant": build_constant_schedule,
    "linear_warmup_cosine": build_linear_warmup_cosine_schedule,
    "linear_warmup_constant": build_linear_warmup_constant_schedule,
}


def build_scheduler(optimizer, cfg):
    name = cfg["scheduler"]["name"]

    if name not in SCHEDULER_BUILDERS:
        raise ValueError(
            f"Unknown scheduler '{name}', "
            f"expected one of {list(SCHEDULER_BUILDERS)}"
        )

    return SCHEDULER_BUILDERS[name](optimizer, cfg)
