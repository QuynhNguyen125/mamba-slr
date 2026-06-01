"""
Pure-PyTorch Discrete Mamba2 SSM for temporal sequence modelling.

Replaces temporal self-attention in the skeleton transformer blocks.
No custom CUDA kernels required — works on any device.

Reference architecture: goombalab/phi-mamba (DiscreteMamba2 mixer),
adapted for classification (bidirectional-friendly, short sequences T≈50).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscreteMamba2(nn.Module):
    """
    Discrete-time Mamba2 SSM.

    Input / Output shape: ``(B, L, d_model)``

    Parameters
    ----------
    d_model    : model (input/output) dimension
    d_state    : SSM state dimension N
    d_conv     : depthwise causal-conv kernel size
    expand     : inner expansion ratio  (d_inner = d_model * expand)
    dt_rank    : rank of the Δ projection  ("auto" → ceil(d_model/16))
    dt_min/max : log-uniform range for initial time steps Δ
    bias       : use bias in linear projections
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        bias: bool = False,
    ) -> None:
        super().__init__()

        self.d_model  = d_model
        self.d_state  = d_state
        self.d_inner  = int(d_model * expand)
        self.d_conv   = d_conv
        self.dt_rank  = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)

        # ── input projection: x → [x_ssm | z] ─────────────────────────
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)

        # ── causal depthwise conv along the sequence dim ────────────────
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,          # causal: trim right side after
            groups=self.d_inner,
            bias=True,
        )
        self.act = nn.SiLU()

        # ── input-dependent B, C, Δ ─────────────────────────────────────
        # x_proj maps x_inner → (dt_rank | d_state | d_state)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        # dt_proj maps dt_rank → d_inner (learnable broadcast of Δ)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # Initialise dt_proj so initial Δ ∈ [dt_min, dt_max] (log-uniform)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        log_dt = (
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        )
        # bias = inverse_softplus(dt) so that softplus(bias) ≈ dt
        inv_sp = log_dt + torch.log(-torch.expm1(-log_dt.exp()))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_sp)
        self.dt_proj.bias._no_weight_decay = True

        # ── A: diagonal state matrix, kept ≤ 0 for stability ───────────
        # Stored as log|A| (positive); A = -exp(A_log) during forward.
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True

        # ── D: skip / residual connection ───────────────────────────────
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True

        # ── output projection ───────────────────────────────────────────
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : Tensor  ``(B, L, d_model)``

        Returns
        -------
        y : Tensor  ``(B, L, d_model)``
        """
        B, L, _ = x.shape

        xz     = self.in_proj(x)                               # (B, L, 2*d_inner)
        x_ssm, z = xz.chunk(2, dim=-1)                        # each (B, L, d_inner)

        # Causal conv — trim right-side padding to keep length = L
        x_conv = self.conv1d(x_ssm.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x_conv = self.act(x_conv)                              # (B, L, d_inner)

        # Input-dependent parameters
        xbc_dt   = self.x_proj(x_conv)                        # (B, L, dt_rank+2*d_state)
        delta_r, B_mat, C_mat = xbc_dt.split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(delta_r))             # (B, L, d_inner)

        # Negative A for stability
        A = -torch.exp(self.A_log.float())                     # (d_inner, d_state)

        y = self._selective_scan(
            x_conv.float(), delta.float(),
            A, B_mat.float(), C_mat.float(),
        )

        y = y.to(x.dtype) * F.silu(z)                         # gating
        return self.out_proj(y)

    # ------------------------------------------------------------------ #
    def _selective_scan(
        self,
        u:     torch.Tensor,   # (B, L, d_inner)
        delta: torch.Tensor,   # (B, L, d_inner)
        A:     torch.Tensor,   # (d_inner, d_state)
        B:     torch.Tensor,   # (B, L, d_state)
        C:     torch.Tensor,   # (B, L, d_state)
    ) -> torch.Tensor:
        """
        Sequential selective scan — O(L) recurrence.

        Efficient for short sequences such as T = 50 (sign-language clips).
        Can be swapped with a parallel scan / mamba-ssm CUDA kernel for
        longer sequences without changing the interface.

        Returns
        -------
        y : (B, L, d_inner)
        """
        batch, L, d_inner = u.shape
        d_state = A.shape[1]

        # Discretise A and B for every (batch, time, state) combination.
        # A_bar[b,t,i,j] = exp( Δ[b,t,i] · A[i,j] )
        # B_bar[b,t,i,j] = Δ[b,t,i] · B[b,t,j]
        A_bar = torch.exp(torch.einsum("bti,ij->btij", delta, A))   # (B,L,d_inner,d_state)
        B_bar = torch.einsum("bti,btj->btij", delta, B)              # (B,L,d_inner,d_state)

        h = u.new_zeros(batch, d_inner, d_state)   # hidden state
        ys: list[torch.Tensor] = []

        for t in range(L):
            # h_t = A_bar_t ⊙ h_{t-1} + B_bar_t ⊙ u_t   (element-wise for diagonal A)
            h = A_bar[:, t] * h + B_bar[:, t] * u[:, t].unsqueeze(-1)

            # y_t = C_t · h_t  +  D ⊙ u_t
            y_t = torch.einsum("bj,bij->bi", C[:, t], h) + self.D * u[:, t]
            ys.append(y_t)

        return torch.stack(ys, dim=1)   # (B, L, d_inner)
