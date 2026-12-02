"""Elastic Looped Transformer (ELT) training helpers: inter-loop self-distillation
(ILSD) weight schedule, intermediate-loop sampling, distillation loss and REPA setup.
"""

import random

import torch
import torch.nn.functional as F

from .models import REPA


class ELTSchedule:
    def __init__(self, cfg, total_steps):
        self.name = cfg["schedule"]["name"]
        self.lambda_max = cfg["lambda"]

        if self.name not in ("constant", "linear_warmup"):
            raise ValueError(
                f"Unknown ELT schedule '{self.name}', "
                "expected 'constant' or 'linear_warmup'"
            )

        if self.name == "linear_warmup":
            self.warmup_steps = int(
                cfg["schedule"]["warmup_ratio"] * total_steps
            )

    def __call__(self, step):
        if self.name == "constant":
            return self.lambda_max

        if self.name == "linear_warmup":
            if step >= self.warmup_steps:
                return self.lambda_max

            return self.lambda_max * step / self.warmup_steps

        raise ValueError(
            f"Unknown ELT schedule '{self.name}', "
            "expected 'constant' or 'linear_warmup'"
        )


def sample_intermediate_loops(cfg, loop_steps):
    strategy = cfg["elt"]["strategy"]
    lmax = loop_steps

    if strategy == "fixed":
        return [
            int(x)
            for x in cfg["elt"]["intermediate_loops"]
        ] + [lmax]

    if strategy == "random":
        l_min = int(cfg["elt"]["l_min"])

        if lmax - 1 < l_min:
            raise ValueError(
                f"l_min ({l_min}) leaves no valid intermediate "
                f"range for loop_steps={lmax}"
            )

        lint = random.randint(l_min, lmax - 1)
        return [lint, lmax]

    raise ValueError(f"Unknown ELT strategy: {strategy}")


def build_distillation(cfg):
    if not cfg["elt"]["enabled"]:
        return None

    name = cfg["elt"]["distillation"].get("type")

    if name is None:
        return None

    if name == "mse":
        return F.mse_loss

    if name == "smooth_l1":
        return F.smooth_l1_loss

    raise ValueError(
        f"Unknown distillation loss: {name}"
    )

def build_repa(cfg, model):
    if not cfg["repa"]["enabled"]:
        return None, None

    encoder_name = cfg["repa"]["encoder"]

    if encoder_name == "dinov2":
        encoder = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vitb14",
        )
        repr_dim = encoder.embed_dim
    else:
        raise ValueError(f"Unknown REPA encoder '{encoder_name}'")

    dit_dim = model.cfg.hidden_size

    repa = REPA(
        dit_dim=dit_dim,
        repr_dim=repr_dim,
    )

    return repa, encoder
