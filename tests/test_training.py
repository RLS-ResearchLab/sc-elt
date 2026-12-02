import copy

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from conftest import DIFFUSION, tiny_dit_cfg, tiny_vae_cfg
from sc_elt.config import load_config
from sc_elt.diffusion import build_diffusion
from sc_elt.inference import load_trained_model
from sc_elt.models import build_model
from sc_elt.registry import Registry
from sc_elt.training import STAGES, DiffusionObjective, ILSDObjective, LoopedDiTStage, Stage, Trainer, VAEStage
from sc_elt.training.checkpoint import save_checkpoint
from sc_elt.training.objectives import ILSD_WEIGHTS, LOOP_STRATEGIES, Objective
from sc_elt.training.optim import build_scheduler

ELT = {
    "enabled": True,
    "strategy": "fixed",
    "intermediate_loops": [1, 2, 3],
    "l_min": 1,
    "distillation": {"type": "mse", "lambda": 0.5, "schedule": {"name": "linear_warmup", "warmup_ratio": 0.5}},
}


def base_train_cfg(tmp_path, total_steps=4, accum=2):
    return {
        "seed": 0,
        "data": {"name": "toy", "image_size": 32, "batch_size": 2, "num_workers": 0},
        "optimizer": {"name": "adamw", "lr": 1e-3, "weight_decay": 0.0, "fused": False},
        "scheduler": {"name": "constant"},
        "train": {
            "total_steps": total_steps,
            "gradient_accumulation_steps": accum,
            "ema_window_ratio": 0.5,
            "mixed_precision": "no",
            "grad_clip_norm": 1e9,
            "log_every": 1,
            "ckpt_every": 1000,
            "checkpoints_dir": str(tmp_path / "checkpoints"),
            "benchmark": False,
        },
        "eval": {"every": 1000},
    }


# --------------------------------------------------------------------- registry / schedules


def test_registry_rejects_unknown_and_duplicate_names():
    reg = Registry("thing")
    reg.register("a")(int)
    with pytest.raises(ValueError, match="Unknown thing 'b'"):
        reg.get("b")
    with pytest.raises(KeyError):
        reg.register("a")(float)


def test_stage_registry_covers_every_model():
    assert {"vae", "dit", "looped_dit"} <= set(STAGES.names())
    assert issubclass(STAGES.get("looped_dit"), STAGES.get("dit"))


def test_lr_warmup_is_measured_in_optimizer_steps():
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    cfg = {"scheduler": {"name": "linear_warmup_constant", "warmup_ratio": 0.1}}
    sched = build_scheduler(opt, cfg, total_optimizer_steps=100)  # warm-up = 10 optimizer steps
    lrs = []
    for _ in range(12):
        lrs.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()
    assert lrs[0] == 0.0 and lrs[5] == pytest.approx(0.5) and lrs[10] == 1.0


def test_ilsd_weight_and_loop_strategies():
    weight = ILSD_WEIGHTS.build("linear_warmup", 0.5, {"warmup_ratio": 0.1}, 1000)
    assert weight(0) == 0 and weight(50) == pytest.approx(0.25) and weight(100) == 0.5
    assert LOOP_STRATEGIES.build("fixed", ELT, 4)() == {1, 2, 3}
    random_strategy = LOOP_STRATEGIES.build("random", {"l_min": 2}, 4)
    assert all(random_strategy() <= {2, 3} for _ in range(20))
    with pytest.raises(ValueError):
        LOOP_STRATEGIES.build("random", {"l_min": 4}, 4)


# --------------------------------------------------------------------------- objectives


def test_ilsd_objective_adds_weighted_distillation():
    model = build_model(tiny_dit_cfg("looped_dit"))
    for p in model.parameters():
        nn.init.normal_(p, std=0.05)
    diffusion = build_diffusion({"diffusion": DIFFUSION})
    batch = (torch.randn(2, 16, 4), torch.tensor([1, 2]))

    torch.manual_seed(0)
    plain = DiffusionObjective(diffusion, 1.0)(model, batch, step=0)
    torch.manual_seed(0)
    ilsd = ILSDObjective(diffusion, 1.0, "mse", loop_steps=4, elt_cfg=ELT, total_steps=10)(model, batch, step=10)

    assert set(plain) == {"loss"} and set(ilsd) == {"loss", "elt"}
    assert ilsd["elt"] > 0
    assert torch.allclose(ilsd["loss"], plain["loss"] + 0.5 * ilsd["elt"])  # warm-up finished: lambda = 0.5
    ilsd["loss"].backward()  # teacher is detached, students receive gradients
    assert model.x_embedder.weight.grad is not None


# -------------------------------------------------------------- trainer (custom stage)


class LinearStage(Stage):
    """A minimal stage, showing that the Trainer only needs the Stage interface."""

    best_metric = "none/none"

    def __init__(self, cfg, device, data):
        super().__init__(cfg, device)
        self.data = data

    def build_model(self):
        model = nn.Linear(2, 1, bias=False)
        nn.init.constant_(model.weight, 1.0)
        return model

    def build_train_loader(self):
        return DataLoader(TensorDataset(*self.data), batch_size=2, shuffle=False)

    def build_objective(self, model):
        class MSE(Objective):
            def __call__(self, model, batch, step):
                x, y = batch
                return {"loss": ((model(x) - y) ** 2).mean()}

        return MSE()

    def build_evaluators(self):
        return {}


def test_gradient_accumulation_uses_every_micro_batch(tmp_path):
    """One optimizer step over 2 micro-batches must use the mean of both gradients."""
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    y = torch.tensor([[0.0], [0.0], [1.0], [3.0]])
    cfg = base_train_cfg(tmp_path, total_steps=2, accum=2)
    cfg["model"] = {"name": "linear", "variant": "-"}
    cfg["optimizer"] = {"name": "sgd", "lr": 0.1, "weight_decay": 0.0}
    trainer = Trainer(cfg, stage=LinearStage(cfg, torch.device("cpu"), (x, y)))
    trainer.fit()

    w = torch.ones(1, 2, requires_grad=True)
    ((x @ w.T - y) ** 2).mean().backward()  # full batch of 4 == mean of the two micro-batch gradients
    expected = torch.ones(1, 2) - 0.1 * w.grad
    assert torch.allclose(trainer.raw_model.weight, expected)


def test_vae_stage_trains_end_to_end(tmp_path):
    images = torch.rand(8, 3, 32, 32) * 2 - 1

    class ToyVAEStage(VAEStage):
        def build_train_loader(self):
            return DataLoader(TensorDataset(images), batch_size=2, shuffle=True, drop_last=True)

        def build_evaluators(self):
            return {}

    cfg = base_train_cfg(tmp_path)
    cfg.update(copy.deepcopy(tiny_vae_cfg()))
    cfg["data"] = {"name": "toy", "image_size": 32, "batch_size": 2, "num_workers": 0}
    cfg["loss"] = {"beta": 1e-6, "lpips_weight": 0.0, "reconstruction": "mse"}
    trainer = Trainer(cfg, stage=ToyVAEStage(cfg, torch.device("cpu")))
    trainer.fit()
    assert (tmp_path / "checkpoints" / "vae_toy_32_run1" / "vae_run1_final.pt").exists()


# ---------------------------------------------------------- full ELT pipeline on toy data


@pytest.fixture
def elt_setup(tmp_path):
    """A trained-VAE checkpoint and a latent cache, as the diffusion stages expect them."""
    vae_cfg = tiny_vae_cfg()
    vae = build_model(vae_cfg)
    vae_path = tmp_path / "vae.pt"
    save_checkpoint(str(vae_path), vae.state_dict(), 0, vae_cfg)

    cache = tmp_path / "latents_train"
    cache.mkdir()
    torch.save({"latents": torch.randn(16, 16, 4), "labels": torch.randint(0, 10, (16,))}, cache / "chunk_00000.pt")

    cfg = base_train_cfg(tmp_path, total_steps=6, accum=2)
    cfg.update(tiny_dit_cfg("looped_dit"))
    cfg["data"].update(batch_size=4, latent_cache_path_train=str(cache))
    cfg.update(
        loss={"diffusion": "mse"},
        eval={"every": 1000, "fid": {"enabled": False}},
        sampling={"enabled": False},
        elt=copy.deepcopy(ELT),
        vae={"checkpoint": str(vae_path)},
    )
    return cfg


def test_elt_trains_saves_and_generates(elt_setup, tmp_path):
    trainer = Trainer(elt_setup)
    assert isinstance(trainer.stage, LoopedDiTStage)
    assert isinstance(trainer.objective, ILSDObjective)
    trainer.fit()

    final = tmp_path / "checkpoints" / "looped_dit_toy_32_run1" / "looped_dit_run1_final.pt"
    assert torch.load(final)["scaling_factor"] == pytest.approx(trainer.stage.scaling_factor)

    trained = load_trained_model(str(final), "cpu")
    images = trained.generator().generate(2, labels=torch.tensor([0, 1]), num_steps=3, loops=2)
    assert images.shape == (2, 3, 32, 32) and images.min() >= 0 and images.max() <= 1


def test_dit_stage_refuses_elt(elt_setup):
    elt_setup.update(tiny_dit_cfg("dit"))
    with pytest.raises(ValueError, match="looped_dit"):
        Trainer(elt_setup)


# ------------------------------------------------------------------------ shipped configs


@pytest.mark.parametrize(
    ("stage_file", "model_name", "elt_enabled"),
    [
        ("vae.yaml", "vae", None),
        ("dit.yaml", "dit", None),
        ("looped_dit.yaml", "looped_dit", False),
        ("elt.yaml", "looped_dit", True),
    ],
)
def test_shipped_configs(stage_file, model_name, elt_enabled):
    cfg = load_config("configs/flowers102.yaml", f"configs/{stage_file}")
    assert cfg["model"]["name"] == model_name
    assert cfg.get("elt", {}).get("enabled") == elt_enabled
    assert model_name in STAGES
