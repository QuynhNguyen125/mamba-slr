"""
MOHWALK distillation for Skeleton-SLR
======================================
Adapted from goombalab/phi-mamba (phi-1.5 → phi-mamba).

Here: SpatialTemporalTransformerWithClassToken (teacher)
      → MambaSLR (student)

Three progressive stages
------------------------
Stage 1  Per-layer temporal-sequence-transformation alignment
         Teacher's temporal attention output ↔ Student's temporal Mamba output,
         given the *same* intermediate hidden state as input.
         → Only temporal_mamba weights are updated.

Stage 2  Block-level hidden-state matching
         Both models process the same skeleton data end-to-end;
         MSE between every corresponding block output (B*M, T+1, V, D).
         → All student weights except embedding/cls_token are updated.

Stage 3  End-to-end distillation
         CE(hard labels) + KL(soft labels, temperature T)
                         + β · MSE(block hidden states)
         → All student weights are updated.

References
----------
Mohawk: https://arxiv.org/abs/2408.09201
TinyBERT: https://arxiv.org/abs/1909.10351  (hidden-state matching)
Hinton KD: https://arxiv.org/abs/1503.02531 (soft-label distillation)
"""

from __future__ import annotations
from contextlib import contextmanager
from typing import Dict, Generator, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================================== #
#  Hook helpers                                                                #
# =========================================================================== #

def _pre_hook(storage: list):
    """Store the first positional input to a module (detached)."""
    def hook(module, inputs):
        storage.append(inputs[0].detach().clone())
    return hook


def _post_hook(storage: list, out_index: int = 0):
    """
    Store one element from a module's output (detached).
    Works for both plain tensors and (tensor, ...) tuples.
    """
    def hook(module, inputs, output):
        val = output[out_index] if isinstance(output, (tuple, list)) else output
        storage.append(val.detach().clone())
    return hook


@contextmanager
def _teacher_capture(
    teacher: nn.Module,
) -> Generator[Tuple[List, List], None, None]:
    """
    Context manager that registers forward hooks on all teacher blocks.

    After ``teacher(x)`` runs inside the context, two lists are populated:

    temporal_attn_outs : list[ Tensor(B*M, V, T+1, D) ]
        Output ``z`` of ``block.multihead_self_attention2`` in each block.
        (The teacher transposes to (B*M, V, T+1, D) before calling that attn.)

    block_outs : list[ Tensor(B*M, T+1, V, D) ]
        Full output of each ``B2TPostNormSpatialTemporalTransformerBlock``.
    """
    temporal_attn_outs: List[torch.Tensor] = []
    block_outs:         List[torch.Tensor] = []
    handles = []

    for block in teacher.blocks:
        # multihead_self_attention2 returns (z, attn); capture z (index 0)
        handles.append(
            block.multihead_self_attention2.register_forward_hook(
                _post_hook(temporal_attn_outs, out_index=0)
            )
        )
        # block itself returns a plain tensor
        handles.append(
            block.register_forward_hook(_post_hook(block_outs))
        )

    yield temporal_attn_outs, block_outs

    for h in handles:
        h.remove()


@contextmanager
def _teacher_temporal_input_capture(
    teacher: nn.Module,
) -> Generator[Tuple[List, List], None, None]:
    """
    Context manager that captures, for each block:
      temporal_inputs  : the tensor fed INTO multihead_self_attention2
                         shape (B*M, V, T+1, D) — already transposed by the block
      temporal_outputs : the ``z`` tensor OUT of multihead_self_attention2
                         shape (B*M, V, T+1, D)
    """
    temporal_inputs:  List[torch.Tensor] = []
    temporal_outputs: List[torch.Tensor] = []
    handles = []

    for block in teacher.blocks:
        handles.append(
            block.multihead_self_attention2.register_forward_pre_hook(
                _pre_hook(temporal_inputs)
            )
        )
        handles.append(
            block.multihead_self_attention2.register_forward_hook(
                _post_hook(temporal_outputs, out_index=0)
            )
        )

    yield temporal_inputs, temporal_outputs

    for h in handles:
        h.remove()


# =========================================================================== #
#  Distiller                                                                   #
# =========================================================================== #

class MOHWALKDistiller:
    """
    Stateless helper — all methods are static.
    Instantiate once and call the stage methods inside your training loop.

    Typical usage
    -------------
    distiller = MOHWALKDistiller()

    # Stage 1
    distiller.freeze_for_stage1(student)
    for batch in loader:
        loss = distiller.stage1_loss(teacher, student, batch["skeleton_data"])
        loss.backward(); optim.step(); optim.zero_grad()

    # Stage 2
    distiller.freeze_for_stage2(student)
    for batch in loader:
        loss = distiller.stage2_loss(teacher, student, batch["skeleton_data"])
        ...

    # Stage 3
    distiller.unfreeze_all(student)
    for batch in loader:
        loss, comps = distiller.stage3_loss(teacher, student, x, labels)
        ...
    """

    # ------------------------------------------------------------------ #
    #  Parameter-group management                                          #
    # ------------------------------------------------------------------ #

    @staticmethod
    def freeze_for_stage1(student: nn.Module) -> None:
        """
        Freeze everything except each block's ``temporal_mamba`` sub-module.
        Only the SSM mixer weights are updated in Stage 1.
        """
        for name, param in student.named_parameters():
            param.requires_grad = "temporal_mamba" in name

    @staticmethod
    def freeze_for_stage2(student: nn.Module) -> None:
        """
        Freeze the embedding, CLS token, and positional encoding.
        Unfreeze everything else (spatial attention, Mamba, FFN, norms).
        """
        frozen_substrings = {"embedding", "cls_token", "spatial_pos_encode"}
        for name, param in student.named_parameters():
            param.requires_grad = not any(k in name for k in frozen_substrings)

    @staticmethod
    def unfreeze_all(student: nn.Module) -> None:
        """Unfreeze all student parameters for Stage 3 end-to-end training."""
        for param in student.parameters():
            param.requires_grad_(True)

    @staticmethod
    def trainable_params(student: nn.Module) -> List[nn.Parameter]:
        """Return only parameters that require gradients (for the optimizer)."""
        return [p for p in student.parameters() if p.requires_grad]

    # ------------------------------------------------------------------ #
    #  Stage 1 — per-layer temporal sequence-transformation alignment      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def stage1_loss(
        teacher: nn.Module,
        student: nn.Module,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Faithful MOHWALK Stage 1.

        For every layer ``l``:
          1. Run teacher forward; collect the exact tensor fed into
             ``block.multihead_self_attention2``  →  ``h_temp_l``
             and its output ``z_l``.  Both shapes: ``(B*M, V, T+1, D)``.
          2. Flatten to ``(B*M·V, T+1, D)`` and run the *student's*
             ``temporal_mamba`` on that same tensor.
          3. Minimise Frobenius-MSE between student output and ``z_l``.

        Only ``temporal_mamba`` weights receive gradients (call
        ``freeze_for_stage1`` before the training loop).

        Returns
        -------
        loss : scalar Tensor
        """
        teacher.eval()

        temp_inputs:  List[torch.Tensor] = []
        temp_outputs: List[torch.Tensor] = []

        with _teacher_temporal_input_capture(teacher) as (temp_inputs, temp_outputs):
            with torch.no_grad():
                teacher(x)

        losses: List[torch.Tensor] = []

        for l, (t_inp, t_out) in enumerate(zip(temp_inputs, temp_outputs)):
            # t_inp, t_out : (B*M, V, T+1, D)  — already on x.device
            BM, V, T_seq, D = t_inp.shape

            # Flatten joint dimension into batch for Mamba  →  (B*M·V, T+1, D)
            inp_flat = t_inp.reshape(BM * V, T_seq, D)

            student_mamba = student.blocks[l].temporal_mamba
            out_flat      = student_mamba(inp_flat)             # (B*M·V, T+1, D)
            out_reshaped  = out_flat.reshape(BM, V, T_seq, D)  # (B*M,   V, T+1, D)

            losses.append(F.mse_loss(out_reshaped, t_out))

        if not losses:
            return x.new_zeros(())

        return torch.stack(losses).mean()

    # ------------------------------------------------------------------ #
    #  Stage 2 — block-level hidden-state matching                         #
    # ------------------------------------------------------------------ #

    @staticmethod
    def stage2_loss(
        teacher: nn.Module,
        student: nn.Module,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Standard intermediate-layer distillation (TinyBERT-style).

        Both models run end-to-end on the same skeleton data ``x``.
        For every layer ``l``:
          MSE( student_block_out[l], teacher_block_out[l] )

        Teacher block outputs have shape ``(B*M, T+1, V, D)``.
        Student ``return_hidden=True`` returns the same shape.

        Returns
        -------
        loss : scalar Tensor
        """
        teacher.eval()

        with _teacher_capture(teacher) as (_, teacher_block_outs):
            with torch.no_grad():
                teacher(x)

        _, student_hidden = student(x, return_hidden=True)

        losses: List[torch.Tensor] = []
        for t_h, s_h in zip(teacher_block_outs, student_hidden):
            losses.append(F.mse_loss(s_h, t_h))

        if not losses:
            return x.new_zeros(())

        return torch.stack(losses).mean()

    # ------------------------------------------------------------------ #
    #  Stage 3 — end-to-end task + soft-label + hidden-state               #
    # ------------------------------------------------------------------ #

    @staticmethod
    def stage3_loss(
        teacher: nn.Module,
        student: nn.Module,
        x: torch.Tensor,
        labels: torch.Tensor,
        temperature: float = 4.0,
        alpha: float = 0.5,
        beta: float = 0.3,
        label_smoothing: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Combined distillation loss.

        total = (1 - α) · CE  +  α · KL_div · T²  +  β · hidden_MSE

        Parameters
        ----------
        teacher, student    : nn.Module
        x                   : skeleton data ``(B, C, T, V, M)``
        labels              : one-hot ``(B, C)`` or integer ``(B,)``
        temperature         : softmax temperature T for KL divergence
        alpha               : weight of soft-label KL term  [0, 1]
        beta                : weight of hidden-state MSE term  [≥ 0]
        label_smoothing     : smoothing for the hard-label CE term

        Returns
        -------
        total_loss : scalar Tensor
        components : dict with keys "ce", "kl", "hidden" (Python floats,
                     for logging only)
        """
        teacher.eval()

        with _teacher_capture(teacher) as (_, teacher_block_outs):
            with torch.no_grad():
                teacher_logits = teacher(x)

        student_logits, student_hidden = student(x, return_hidden=True)

        # ── 1. hard-label cross-entropy ─────────────────────────────
        target = labels.argmax(dim=-1) if labels.dim() > 1 else labels.long()
        ce_loss = F.cross_entropy(student_logits, target, label_smoothing=label_smoothing)

        # ── 2. soft-label KL divergence (Hinton 2015) ───────────────
        log_p_student = F.log_softmax(student_logits / temperature, dim=-1)
        p_teacher     = F.softmax(teacher_logits   / temperature, dim=-1)
        kl_loss       = (
            F.kl_div(log_p_student, p_teacher, reduction="batchmean")
            * (temperature ** 2)
        )

        # ── 3. hidden-state MSE ─────────────────────────────────────
        hidden_losses: List[torch.Tensor] = [
            F.mse_loss(s_h, t_h)
            for s_h, t_h in zip(student_hidden, teacher_block_outs)
        ]
        hidden_loss = torch.stack(hidden_losses).mean() if hidden_losses else x.new_zeros(())

        # ── total ───────────────────────────────────────────────────
        total = (1.0 - alpha) * ce_loss + alpha * kl_loss + beta * hidden_loss

        components = {
            "ce":     ce_loss.item(),
            "kl":     kl_loss.item(),
            "hidden": hidden_loss.item(),
        }
        return total, components
