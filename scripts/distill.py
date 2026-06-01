"""
MOHWALK Distillation Script
============================
Teacher : SpatialTemporalTransformerWithClassToken  (frozen, loaded from checkpoint)
Student : MambaSLR                                  (trained, optionally seeded from prior stage)

Three-stage progressive training — run each stage separately:

  Stage 1 — Temporal mixer alignment (only Mamba weights)
  --------------------------------------------------------
  python distill.py distill.stage=1 \\
      distill.teacher_ckpt=outputs/train/.../best.ckpt

  Stage 2 — Block hidden-state matching (all except embedding)
  -------------------------------------------------------------
  python distill.py distill.stage=2 \\
      distill.teacher_ckpt=outputs/train/.../best.ckpt \\
      distill.student_ckpt=outputs/distill/stage1/.../best.ckpt

  Stage 3 — End-to-end  CE + KL + hidden-MSE  (all weights)
  -----------------------------------------------------------
  python distill.py distill.stage=3 \\
      distill.teacher_ckpt=outputs/train/.../best.ckpt \\
      distill.student_ckpt=outputs/distill/stage2/.../best.ckpt
"""

from __future__ import annotations

import math
import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchmetrics
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger
from lightning.pytorch import seed_everything

import hydra
from omegaconf import DictConfig, OmegaConf
from dotenv import load_dotenv
import wandb

from sstan.datamodule import build_lightning_data_module
from sstan.models import build_model
from sstan.models.transformers import SpatialTemporalTransformerWithClassToken
from sstan.models.mamba import MambaSLR
from sstan.distillation import MOHWALKDistiller

load_dotenv()


# =========================================================================== #
#  LR scheduler                                                               #
# =========================================================================== #

class LinearWarmupCosineAnnealingLR(torch.optim.lr_scheduler.LRScheduler):
    def __init__(self, optimizer, warmup_epochs, max_epochs,
                 warmup_start_lr=1e-8, eta_min=1e-8, last_epoch=-1):
        self.warmup_epochs   = warmup_epochs
        self.max_epochs      = max_epochs
        self.warmup_start_lr = warmup_start_lr
        self.eta_min         = eta_min
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch == 0:
            return [self.warmup_start_lr] * len(self.base_lrs)
        if self.last_epoch < self.warmup_epochs:
            return [
                g["lr"] + (base - self.warmup_start_lr) / (self.warmup_epochs - 1)
                for base, g in zip(self.base_lrs, self.optimizer.param_groups)
            ]
        progress = (self.last_epoch - self.warmup_epochs) / max(
            1, self.max_epochs - self.warmup_epochs
        )
        return [
            self.eta_min + (base - self.eta_min) * (1 + math.cos(math.pi * progress)) / 2
            for base in self.base_lrs
        ]


# =========================================================================== #
#  Model builders                                                              #
# =========================================================================== #

def _strip_prefix(state_dict: dict, *prefixes: str) -> dict:
    """Remove one of the given key-prefixes (first match wins)."""
    out = {}
    for k, v in state_dict.items():
        new_k = k
        for prefix in prefixes:
            if k.startswith(prefix):
                new_k = k[len(prefix):]
                break
        out[new_k] = v
    return out


def build_teacher(cfg: DictConfig) -> nn.Module:
    """
    Instantiate the teacher (SpatialTemporalTransformerWithClassToken) from
    ``distill.teacher_model_args`` and load weights from ``distill.teacher_ckpt``.
    The teacher is returned fully frozen in eval mode.
    """
    teacher_args = OmegaConf.to_container(cfg.distill.teacher_model_args, resolve=True)

    teacher = SpatialTemporalTransformerWithClassToken(
        in_channels=cfg.data.in_channels,
        num_classes=cfg.data.num_classes,
        seq_len=cfg.data.seq_len,
        n_joints=cfg.data.n_joints,
        **teacher_args,
    )

    ckpt_path = cfg.distill.teacher_ckpt
    if not ckpt_path:
        raise ValueError(
            "distill.teacher_ckpt is required.\n"
            "Set it on the command line:  distill.teacher_ckpt=path/to/teacher.ckpt"
        )

    raw = torch.load(ckpt_path, map_location="cpu")
    sd  = raw.get("state_dict", raw)
    # Lightning wraps model weights under "model.*" prefix
    sd_clean = _strip_prefix(sd, "model.")
    missing, unexpected = teacher.load_state_dict(sd_clean, strict=False)
    if missing:
        print(f"[teacher] {len(missing)} missing keys (first 5): {missing[:5]}")
    if unexpected:
        print(f"[teacher] {len(unexpected)} unexpected keys (first 5): {unexpected[:5]}")

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    print(f"[teacher] Loaded from: {ckpt_path}")
    param_count = sum(p.numel() for p in teacher.parameters())
    print(f"[teacher] Parameters: {param_count:,}")
    return teacher


def build_student(cfg: DictConfig) -> nn.Module:
    """
    Instantiate MambaSLR from ``cfg.model.model_args`` and optionally
    load weights from ``distill.student_ckpt`` (prior stage checkpoint).
    """
    student = build_model(cfg)   # uses cfg.model = mamba_slr

    ckpt_path = cfg.distill.student_ckpt
    if ckpt_path:
        raw   = torch.load(ckpt_path, map_location="cpu")
        sd    = raw.get("state_dict", raw)
        # LightningDistillModel stores student under "student.*" prefix
        sd_clean = _strip_prefix(sd, "student.", "model.")
        missing, unexpected = student.load_state_dict(sd_clean, strict=False)
        if missing:
            print(f"[student] {len(missing)} missing keys (first 5): {missing[:5]}")
        print(f"[student] Loaded checkpoint: {ckpt_path}")
    else:
        print("[student] Starting from random initialisation.")

    param_count = sum(p.numel() for p in student.parameters())
    print(f"[student] Parameters: {param_count:,}")
    return student


# =========================================================================== #
#  Lightning module                                                            #
# =========================================================================== #

class LightningDistillModel(L.LightningModule):
    """
    Wraps (frozen teacher + trainable student) for MOHWALK distillation.

    • Stage 1 / 2 : distillation-only training_step
    • Stage 3     : distillation + student accuracy tracking
    • Validation  : always uses student classification accuracy (all stages)
    """

    def __init__(
        self,
        teacher: nn.Module,
        student: nn.Module,
        cfg: DictConfig,
    ) -> None:
        super().__init__()
        # Do NOT call save_hyperparameters() because teacher/student are large
        self.teacher = teacher
        self.student = student
        self.cfg     = cfg
        self.stage   = cfg.distill.stage

        # k-copies ensemble for validation / test (same as train.py)
        self.num_copies = cfg.data.num_copies
        try:
            self.valid_strategy = cfg.data.sampling_strategy.valid
            self.test_strategy  = cfg.data.sampling_strategy.test
        except Exception:
            self.valid_strategy = None
            self.test_strategy  = None

        self.topk            = sorted(cfg.topk)
        self.label_smoothing = cfg.label_smooting   # used in stage-3 CE term

        # ── Stage-wise parameter freezing ─────────────────────────────
        if self.stage == 1:
            MOHWALKDistiller.freeze_for_stage1(self.student)
            trainable = sum(p.numel() for p in self.student.parameters() if p.requires_grad)
            print(f"[Stage 1] Trainable params (Mamba only): {trainable:,}")
        elif self.stage == 2:
            MOHWALKDistiller.freeze_for_stage2(self.student)
            trainable = sum(p.numel() for p in self.student.parameters() if p.requires_grad)
            print(f"[Stage 2] Trainable params: {trainable:,}")
        else:
            MOHWALKDistiller.unfreeze_all(self.student)
            trainable = sum(p.numel() for p in self.student.parameters())
            print(f"[Stage 3] Trainable params (all): {trainable:,}")

        # Teacher always frozen
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        # ── Metrics ───────────────────────────────────────────────────
        num_cls = cfg.data.num_classes
        metric_dict = {
            f"accuracy_PI@{str(k).zfill(2)}": torchmetrics.classification.Accuracy(
                task="multiclass", num_classes=num_cls, average="micro", top_k=k
            )
            for k in self.topk
        } | {
            f"accuracy_PC@{str(k).zfill(2)}": torchmetrics.classification.Accuracy(
                task="multiclass", num_classes=num_cls, average="macro", top_k=k
            )
            for k in self.topk
        }
        self.train_metrics = torchmetrics.MetricCollection(metric_dict, prefix="train_")
        self.valid_metrics = self.train_metrics.clone(prefix="valid_")
        self.test_metrics  = self.train_metrics.clone(prefix="test_")

    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.student(x)

    # ------------------------------------------------------------------ #
    def configure_optimizers(self):
        # Only parameters that still require gradients
        params = [p for p in self.student.parameters() if p.requires_grad]

        # Stage 1 uses higher LR — only a small set of Mamba weights
        lr = self.cfg.stage1_lr if self.stage == 1 else self.cfg.optim_args.lr

        optimizer = optim.AdamW(
            params,
            lr           = lr,
            betas        = tuple(self.cfg.optim_args.betas),
            weight_decay = self.cfg.optim_args.weight_decay,
            eps          = self.cfg.optim_args.eps,
        )
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer,
            warmup_epochs    = self.cfg.scheduler_args.warmup_epoch,
            max_epochs       = self.cfg.epochs,
            warmup_start_lr  = self.cfg.scheduler_args.warmup_lr_init,
            eta_min          = self.cfg.scheduler_args.min_lr,
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    # ------------------------------------------------------------------ #
    #  Training step                                                       #
    # ------------------------------------------------------------------ #

    def training_step(self, batch, batch_idx):
        x     = batch["skeleton_data"]
        label = batch["label"]

        # ── Stage 1: per-layer temporal mixer alignment ────────────────
        if self.stage == 1:
            loss = MOHWALKDistiller.stage1_loss(self.teacher, self.student, x)
            self.log("train_mixer_loss", loss,
                     on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

        # ── Stage 2: block hidden-state matching ───────────────────────
        elif self.stage == 2:
            loss = MOHWALKDistiller.stage2_loss(self.teacher, self.student, x)
            self.log("train_hidden_loss", loss,
                     on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

        # ── Stage 3: CE + KL + hidden ──────────────────────────────────
        else:
            loss, comps = MOHWALKDistiller.stage3_loss(
                self.teacher, self.student, x, label,
                temperature     = self.cfg.distill.temperature,
                alpha           = self.cfg.distill.alpha,
                beta            = self.cfg.distill.beta,
                label_smoothing = self.label_smoothing,
            )
            self.log_dict(
                {f"train_{k}_loss": v for k, v in comps.items()},
                on_step=True, on_epoch=True, logger=True, sync_dist=True,
            )
            # Track student accuracy in stage 3
            with torch.no_grad():
                pred   = self.student(x)
                target = label.argmax(dim=-1) if label.dim() > 1 else label.long()
                self.train_metrics.update(pred, target)

        self.log("train_loss", loss,
                 on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        return loss

    def on_train_epoch_end(self):
        if self.stage == 3:
            self.log_dict(self.train_metrics.compute(), logger=True, on_epoch=True, sync_dist=True)
        self.train_metrics.reset()

    # ------------------------------------------------------------------ #
    #  Validation step  (student accuracy — all stages)                   #
    # ------------------------------------------------------------------ #

    def validation_step(self, batch, batch_idx):
        x     = batch["skeleton_data"]
        label = batch["label"]
        target = label.argmax(dim=-1) if label.dim() > 1 else label.long()

        if self.valid_strategy == "k_copies":
            preds  = []
            stride = x.size(2) // self.num_copies
            for j in range(self.num_copies):
                preds.append(self.student(x[:, :, j * stride: (j + 1) * stride]))
            pred = torch.stack(preds, dim=1).mean(dim=1)
        else:
            pred = self.student(x)

        loss = F.cross_entropy(pred, target)
        self.log("valid_loss", loss,
                 on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.valid_metrics.update(pred, target)
        return loss

    def on_validation_epoch_end(self):
        self.log_dict(self.valid_metrics.compute(), logger=True, on_epoch=True, sync_dist=True)
        self.valid_metrics.reset()

    # ------------------------------------------------------------------ #
    #  Test step                                                           #
    # ------------------------------------------------------------------ #

    def test_step(self, batch, batch_idx):
        x     = batch["skeleton_data"]
        label = batch["label"]
        target = label.argmax(dim=-1) if label.dim() > 1 else label.long()

        if self.test_strategy == "k_copies":
            preds  = []
            stride = x.size(2) // self.num_copies
            for j in range(self.num_copies):
                preds.append(self.student(x[:, :, j * stride: (j + 1) * stride]))
            pred = torch.stack(preds, dim=1).mean(dim=1)
        else:
            pred = self.student(x)

        loss = F.cross_entropy(pred, target)
        self.log("test_loss", loss,
                 on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        self.test_metrics.update(pred, target)

    def on_test_epoch_end(self):
        self.log_dict(self.test_metrics.compute(), logger=True, on_epoch=True, sync_dist=True)
        self.test_metrics.reset()


# =========================================================================== #
#  Utilities                                                                   #
# =========================================================================== #

def fix_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark     = False
    torch.backends.cudnn.deterministic = True


# =========================================================================== #
#  Entry point                                                                 #
# =========================================================================== #

@hydra.main(version_base=None, config_path="conf", config_name="distill")
def distill(cfg: DictConfig) -> None:
    fix_seed(cfg.seed)
    seed_everything(seed=cfg.seed, workers=True)

    print("=" * 60)
    print(f"  MOHWALK Distillation  —  Stage {cfg.distill.stage}")
    print("=" * 60)
    print(OmegaConf.to_yaml(cfg))

    # ── data ──────────────────────────────────────────────────────────
    datamodule = build_lightning_data_module(cfg)

    # ── teacher ───────────────────────────────────────────────────────
    teacher = build_teacher(cfg)

    # ── student ───────────────────────────────────────────────────────
    student = build_student(cfg)

    # ── Lightning wrapper ──────────────────────────────────────────────
    model = LightningDistillModel(teacher=teacher, student=student, cfg=cfg)

    # ── logger ────────────────────────────────────────────────────────
    output_dir   = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    wandb_kwargs = OmegaConf.to_container(cfg.wandb, resolve=True)

    if wandb_kwargs.pop("enabled", False):
        logger = WandbLogger(**wandb_kwargs)
        logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))
    else:
        logger = TensorBoardLogger(
            save_dir=output_dir,
            name="tensorboard_logs",
            version="",
        )

    # ── checkpoint (monitor student val accuracy) ──────────────────────
    checkpoint_cb = ModelCheckpoint(
        dirpath   = f"{output_dir}/checkpoints",
        filename  = f"stage{cfg.distill.stage}-{{epoch}}-{{valid_loss:.4f}}-{{valid_accuracy_PI@01:.4f}}",
        monitor   = "valid_accuracy_PI@01",
        mode      = "max",
        save_last = True,
    )

    # ── trainer ───────────────────────────────────────────────────────
    trainer = L.Trainer(
        max_epochs              = cfg.epochs,
        accumulate_grad_batches = cfg.accum_iter,
        gradient_clip_val       = cfg.gradient_clip,
        precision               = "bf16-mixed",
        logger                  = logger,
        callbacks               = [checkpoint_cb],
        deterministic           = True,
        devices                 = 1,
        strategy                = "ddp",
    )

    trainer.fit(model=model, datamodule=datamodule)
    trainer.validate(ckpt_path="best", datamodule=datamodule)
    trainer.test(ckpt_path="best", datamodule=datamodule)

    best_score = checkpoint_cb.best_model_score
    if best_score is not None:
        best_val = best_score.item()
        print(f"\n[Stage {cfg.distill.stage}] Best valid_accuracy_PI@01 = {best_val:.4f}")
        print(f"  Best checkpoint: {checkpoint_cb.best_model_path}")
        if isinstance(logger, WandbLogger):
            logger.experiment.summary[
                f"best_valid_accuracy_PI@01_stage{cfg.distill.stage}"
            ] = best_val

    wandb.finish()


if __name__ == "__main__":
    distill()
