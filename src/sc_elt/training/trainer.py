"""The generic training loop, shared by every stage.

Everything model-specific comes from the :class:`~sc_elt.training.stages.Stage`; the loss of a
batch comes from its :class:`~sc_elt.training.objectives.Objective`.

Steps: ``train.total_steps`` counts **micro-batches**. With gradient accumulation the optimizer,
LR schedule and EMA advance once every ``gradient_accumulation_steps`` micro-batches.
"""

import math
import os

import torch
import wandb

from ..utils import EMA, InfiniteDataLoader, set_seed
from .checkpoint import load_checkpoint, resolve_resume_path, save_checkpoint, upload_to_wandb, wants_upload
from .optim import build_optimizer, build_scheduler
from .stages import Stage, build_stage


def next_run_dir(base_dir: str, experiment: str) -> tuple[str, int]:
    """``<base_dir>/<experiment>_run<N>`` with N one above the highest existing run."""
    prefix = f"{experiment}_run"
    existing = [d[len(prefix) :] for d in os.listdir(base_dir)] if os.path.isdir(base_dir) else []
    run = max((int(s) for s in existing if s.isdigit()), default=0) + 1
    return os.path.join(base_dir, f"{prefix}{run}"), run


class Trainer:
    def __init__(self, cfg: dict, stage: Stage | None = None):
        from accelerate import Accelerator

        self.cfg = cfg
        train = cfg["train"]
        set_seed(cfg["seed"])
        torch.backends.cudnn.benchmark = train.get("benchmark", True)
        torch.backends.cudnn.deterministic = train.get("deterministic", False)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = train.get("allow_tf32", True)

        self.accum = train.get("gradient_accumulation_steps", 1)
        self.accelerator = Accelerator(
            mixed_precision=train.get("mixed_precision", "no"), gradient_accumulation_steps=self.accum
        )
        self.device = self.accelerator.device
        self.total_steps = train["total_steps"]
        optimizer_steps = math.ceil(self.total_steps / self.accum)

        experiment = f"{cfg['model']['name']}_{cfg['data']['name']}_{cfg['data']['image_size']}"
        self.run_dir, cfg["run_number"] = next_run_dir(train.get("checkpoints_dir", "checkpoints"), experiment)
        self.run_name = f"{cfg['model']['name']}_run{cfg['run_number']}"

        self.stage = stage or build_stage(cfg, self.device)
        model = self.stage.build_model()
        optimizer = build_optimizer(model, cfg)
        scheduler = build_scheduler(optimizer, cfg, optimizer_steps)
        self.ema = EMA(model, decay=max(0.0, 1 - 1 / (train["ema_window_ratio"] * optimizer_steps)))
        loader = self.stage.build_train_loader()

        self.model, self.optimizer, self.scheduler, loader = self.accelerator.prepare(
            model, optimizer, scheduler, loader
        )
        self.raw_model = self.accelerator.unwrap_model(self.model)
        self.batches = InfiniteDataLoader(loader)
        self.objective = self.stage.build_objective(self.raw_model)
        self.evaluators = self.stage.build_evaluators()

        self.start_step = 0
        resume = resolve_resume_path(cfg)
        if resume:
            self.start_step = (
                load_checkpoint(resume, self.raw_model, self.optimizer, self.scheduler, self.ema, self.device) + 1
            )
            print(f"Resumed from {resume}, continuing at step {self.start_step}")
        if train.get("use_compile", False):
            self.model = torch.compile(self.model)

        self.best = {"value": math.inf}
        self._running: dict[str, float] = {}
        self._running_count = 0

        if self.is_main:
            os.makedirs(self.run_dir, exist_ok=True)
            wandb.init(
                project=f"elt-{cfg['model']['name']}",
                name=f"{experiment}:{cfg['model']['variant']}:run{cfg['run_number']}",
                config=cfg,
            )

    @property
    def is_main(self) -> bool:
        return self.accelerator.is_main_process

    # ------------------------------------------------------------------ loop

    def fit(self) -> None:
        for step in range(self.start_step, self.total_steps):
            losses, batch_size = self.train_step(next(self.batches), step)
            self.log_losses(step, losses, batch_size)
            if step > 0 and self._due("eval", step):
                self.evaluate(step)
            if step > 0 and self.cfg.get("sampling", {}).get("enabled", False) and self._due("sampling", step):
                self.log_samples(step)
            if step > 0 and step % self.cfg["train"]["ckpt_every"] == 0:
                self.save(f"{step}", step, upload=wants_upload(self.cfg, "periodic", step))
        self.save("final", self.total_steps, upload=wants_upload(self.cfg, "final"))
        self.save_best()
        if self.is_main:
            wandb.finish()

    def train_step(self, batch, step: int):
        with self.accelerator.accumulate(self.model):
            with self.accelerator.autocast():
                losses = self.objective(self.model, batch, step)
            self.accelerator.backward(losses["loss"])
            if self.accelerator.sync_gradients:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.cfg["train"]["grad_clip_norm"])
            # Inside accumulate(): these only act on the micro-batch that completes an optimizer step.
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
        if self.accelerator.sync_gradients:
            self.ema.update(self.raw_model, step=step // self.accum)
        batch_size = (batch[0] if isinstance(batch, (tuple, list)) else batch).shape[0]
        return losses, batch_size

    def _due(self, section: str, step: int) -> bool:
        return step % self.cfg[section]["every"] == 0

    # --------------------------------------------------------------- logging

    def log_losses(self, step: int, losses: dict, batch_size: int) -> None:
        for name, value in losses.items():
            self._running[name] = self._running.get(name, 0.0) + value.detach().item() * batch_size
        self._running_count += batch_size
        if step % self.cfg["train"]["log_every"] != 0:
            return
        metrics = {name: total / self._running_count for name, total in self._running.items()}
        self._running, self._running_count = {}, 0
        if self.is_main:
            lr = self.scheduler.get_last_lr()[0]
            wandb.log({**{f"train/{k}": v for k, v in metrics.items()}, "train/lr": lr, "step": step})
            print(f"step {step} | lr {lr:.3e} | " + " ".join(f"{k}: {v:.5f}" for k, v in metrics.items()))

    @torch.no_grad()
    def evaluate(self, step: int) -> None:
        if not self.is_main:
            return
        logs = {"step": step}
        with self.ema.averaged(self.raw_model):
            self.raw_model.eval()
            for name, evaluator in self.evaluators.items():
                result = evaluator.evaluate(self.raw_model)
                logs.update({f"eval/{name}/{k}": v for k, v in result.metrics.items()})
                logs.update({f"eval/{name}/{k}": wandb.Image(img) for k, img in result.images.items()})
                print(f"eval step {step} | {name}: " + " ".join(f"{k}: {v:.5f}" for k, v in result.metrics.items()))
            self.raw_model.train()
        wandb.log(logs)
        self._track_best(step, logs.get(f"eval/{self.stage.best_metric}"))

    def _track_best(self, step: int, value: float | None) -> None:
        if value is None or value >= self.best["value"]:
            return
        self.best = {
            "value": value,
            "step": step,
            "model": {k: v.detach().cpu().clone() for k, v in self.raw_model.state_dict().items()},
            "ema": {k: v.detach().cpu().clone() for k, v in self.ema.shadow.items()},
        }
        print(f"step {step}: new best {self.stage.best_metric} = {value:.5f}")

    @torch.no_grad()
    def log_samples(self, step: int) -> None:
        if not self.is_main:
            return
        with self.ema.averaged(self.raw_model):
            self.raw_model.eval()
            images = self.stage.sample_images(self.raw_model)
            self.raw_model.train()
        if images is not None:
            wandb.log({"samples": [wandb.Image(img) for img in images], "step": step})

    # ----------------------------------------------------------- checkpoints

    def _path(self, tag: str) -> str:
        return os.path.join(self.run_dir, f"{self.run_name}_{tag}.pt")

    def save(self, tag: str, step: int, upload: bool, model_state=None, ema_shadow=None) -> None:
        if not self.is_main:
            return
        path = self._path(tag)
        save_checkpoint(
            path,
            model_state if model_state is not None else self.raw_model.state_dict(),
            step,
            self.cfg,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            ema_shadow=ema_shadow if ema_shadow is not None else self.ema.shadow,
            extras=self.stage.checkpoint_extras(),
        )
        if upload:
            upload_to_wandb(path, step)

    def save_best(self) -> None:
        if "step" in self.best:
            self.save("best", self.best["step"], wants_upload(self.cfg, "best"), self.best["model"], self.best["ema"])
