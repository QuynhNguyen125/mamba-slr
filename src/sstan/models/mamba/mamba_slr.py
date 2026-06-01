"""
Mamba-SLR: Skeleton-based Sign Language Recognition with Mamba2 temporal modelling.

Design
------
Each transformer block in the teacher contains:
  1. Spatial MultiHeadSelfAttention  (over joint dimension V)
  2. Temporal RelPos-MultiHeadSelfAttention (over time dimension T)  ← replaced
  3. FeedForward Network

In the student we keep (1) and (3) identical to the teacher and replace (2)
with DiscreteMamba2, so:
  • spatial structure / joint interactions are preserved exactly
  • temporal modelling capacity is replaced by the SSM
  • block shapes / norms mirror the teacher for hidden-state alignment

The CLS-token convention (prepend a learnable CLS at time-position 0, read it
out at the end) is preserved so student and teacher hidden states have the same
(B*M, T+1, V, D) shape at each layer boundary.
"""

from __future__ import annotations
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision

from ..transformers.modules.attention import MultiHeadSelfAttention
from ..transformers.modules.pos_encode import SinusoidalPositionalEncoding
from ..transformers.postnorm_transformer import FeedForwardNetwork
from .discrete_mamba2 import DiscreteMamba2


# =========================================================================== #
#  Single block                                                                #
# =========================================================================== #

class SpatialTemporalMambaBlock(nn.Module):
    """
    Post-norm spatial-attention + Mamba2 temporal block.

    Mirrors ``B2TPostNormSpatialTemporalTransformerBlock`` from the teacher:
      - post-norm after spatial attn
      - post-norm after temporal op
      - FFN with an *additional* B2T skip  (``x_ffn + drop(ffn(x_ffn)) + x_ffn``)
      - post-norm after FFN

    Input / output shape: ``(B, T, V, D)``
    """

    def __init__(
        self,
        d_model: int,
        head_dim: int,
        n_heads: int,
        d_state: int = 64,
        d_conv: int = 4,
        mamba_expand: int = 2,
        ffn_expand_ratio: float = 4.0,
        ffn_dropout_ratio: float = 0.25,
        stochastic_depth_rate: float = 0.0,
        bias: bool = False,
        **kwargs,          # absorb seq_len / n_joints forwarded from the factory
    ) -> None:
        super().__init__()

        # -- spatial attention (identical to teacher) ---------------------
        self.spatial_attn = MultiHeadSelfAttention(d_model, head_dim, n_heads, bias=bias)
        self.norm1 = nn.LayerNorm(d_model)

        # -- temporal Mamba2 (replaces temporal attention) ----------------
        self.temporal_mamba = DiscreteMamba2(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=mamba_expand,
            bias=bias,
        )
        self.norm2 = nn.LayerNorm(d_model)

        # -- FFN (identical expansion / dropout to teacher) ---------------
        self.ffn = FeedForwardNetwork(d_model, ffn_expand_ratio, ffn_dropout_ratio, bias)
        self.norm3 = nn.LayerNorm(d_model)

        self.drop_path = (
            torchvision.ops.StochasticDepth(stochastic_depth_rate, mode="row")
            if stochastic_depth_rate > 0
            else nn.Identity()
        )

    # ------------------------------------------------------------------ #
    def forward(
        self,
        x: torch.Tensor,
        return_mamba_out: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x               : (B, T, V, D)
        return_mamba_out: if True, also return the raw Mamba residual with
                          shape ``(B, V, T, D)`` to match the teacher's
                          temporal-attention output shape for Stage-1 alignment.

        Returns
        -------
        x          : (B, T, V, D)
        mamba_out  : (B, V, T, D)  — only when return_mamba_out=True
        """
        B, T, V, D = x.shape

        # ── 1. spatial self-attention (post-norm) ──────────────────────
        z_s, _ = self.spatial_attn(x)                  # (B, T, V, D)
        x = self.norm1(x + self.drop_path(z_s))        # post-norm

        # ── 2. temporal Mamba2 ─────────────────────────────────────────
        # Fold V into the batch dimension so Mamba sees  (B·V, T, D)
        x_t = x.transpose(1, 2).reshape(B * V, T, D)   # (B*V, T, D)
        mamba_flat = self.temporal_mamba(x_t)           # (B*V, T, D)
        mamba_out  = mamba_flat.reshape(B, V, T, D)     # (B,  V, T, D)

        # Transpose back so the residual is (B, T, V, D)
        x = self.norm2(x + self.drop_path(mamba_out.transpose(1, 2)))

        # ── 3. FFN with extra B2T skip (mirrors teacher) ────────────────
        x_ffn_in = x
        x = self.norm3(x + self.drop_path(self.ffn(x)) + x_ffn_in)

        if return_mamba_out:
            # mamba_out shape (B, V, T, D) matches teacher's temporal-attn
            # output z captured after block.multihead_self_attention2(...)
            return x, mamba_out
        return x


# =========================================================================== #
#  Full model                                                                  #
# =========================================================================== #

class MambaSLR(nn.Module):
    """
    Student model for MOHWALK distillation.

    Interface-compatible with ``SpatialTemporalTransformerWithClassToken``:
    same ``__init__`` signature, same ``forward(skeleton_data)`` → logits,
    plus an optional ``return_hidden=True`` flag for distillation.

    Skeleton data format: ``(B, C, T, V, M)``
    Output             : logits ``(B, num_classes)``
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        seq_len: int,
        n_joints: int,
        embedding_dim: int,
        n_blocks: int,
        head_dim: int,
        n_heads: int,
        d_state: int = 64,
        d_conv: int = 4,
        mamba_expand: int = 2,
        ffn_expand_ratio: float = 4.0,
        ffn_dropout_ratio: float = 0.25,
        max_stochastic_depth_rate: float = 0.25,
        use_bias: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()

        self.in_channels   = in_channels
        self.num_classes   = num_classes
        self.seq_len       = seq_len + 1   # +1 for CLS token — mirrors teacher
        self.n_joints      = n_joints
        self.embedding_dim = embedding_dim
        self.n_blocks      = n_blocks

        # ── CLS token + embedding (identical to teacher) ─────────────
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.embedding = nn.Linear(in_channels, embedding_dim, bias=use_bias)
        self.spatial_pos_encode = SinusoidalPositionalEncoding(embedding_dim, n_joints)

        # ── Blocks with linearly increasing stochastic depth ──────────
        depth_rates = np.linspace(0.0, max_stochastic_depth_rate, n_blocks)
        self.blocks = nn.ModuleList([
            SpatialTemporalMambaBlock(
                d_model           = embedding_dim,
                head_dim          = head_dim,
                n_heads           = n_heads,
                d_state           = d_state,
                d_conv            = d_conv,
                mamba_expand      = mamba_expand,
                ffn_expand_ratio  = ffn_expand_ratio,
                ffn_dropout_ratio = ffn_dropout_ratio,
                stochastic_depth_rate = float(dr),
                bias              = use_bias,
            )
            for dr in depth_rates
        ])

        # ── classification head ───────────────────────────────────────
        self.fc = nn.Linear(embedding_dim, num_classes, bias=use_bias)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.embedding.weight, std=0.02)
        nn.init.trunc_normal_(self.fc.weight, std=0.02)
        if self.fc.bias is not None:
            nn.init.zeros_(self.fc.bias)

    # ------------------------------------------------------------------ #
    def forward(
        self,
        skeleton_data: torch.Tensor,
        return_hidden: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Parameters
        ----------
        skeleton_data : (B, C, T, V, M)
        return_hidden : if True return (logits, hidden_states) where
                        hidden_states[l] has shape (B*M, T+1, V, D)

        Returns
        -------
        logits                        when return_hidden=False
        (logits, hidden_states)       when return_hidden=True
        """
        out = self.extract_feature(skeleton_data, return_hidden=return_hidden)

        if return_hidden:
            feat, hidden = out
            return self.fc(feat), hidden

        return self.fc(out)

    # ------------------------------------------------------------------ #
    def extract_feature(
        self,
        skeleton_data: torch.Tensor,
        return_hidden: bool = False,
    ):
        """
        Parameters
        ----------
        skeleton_data : (B, C, T, V, M)

        Returns
        -------
        feat                  : (B, D)
        hidden_states         : list of (B*M, T+1, V, D) — only when return_hidden
        """
        B, C, T, V, M = skeleton_data.size()

        # Rearrange to (B*M, T, V, C) then embed
        x = skeleton_data.transpose(1, -1).contiguous().view(-1, T, V, C)  # (B*M, T, V, C)
        x = self.embedding(x)                                               # (B*M, T, V, D)

        # Prepend CLS token along the temporal dimension — same as teacher
        BM = B * M
        cls = self.cls_token.expand(BM, -1, V, -1)   # (B*M, 1, V, D)  [PyTorch prepends dim]
        x   = torch.cat([cls, x], dim=1)              # (B*M, T+1, V, D)

        x = self.spatial_pos_encode(x)

        hidden_states: Optional[List[torch.Tensor]] = [] if return_hidden else None

        for block in self.blocks:
            x = block(x)
            if return_hidden:
                hidden_states.append(x.clone())

        # Read out CLS token, average over joints — identical to teacher
        feat = x[:, 0].contiguous().view(B, V, -1).mean(dim=1)   # (B, D)

        if return_hidden:
            return feat, hidden_states
        return feat
