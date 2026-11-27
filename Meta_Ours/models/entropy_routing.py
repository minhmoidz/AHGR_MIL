"""
entropy_routing.py — Base modules for HIER-MIL entropy-guided routing.

Two stateless-by-design components shared by IERPatch (patch-level)
and AHGRModule (group-level):

    MultiClassEntropyHead   — Linear(D,C) + softmax → normalized Shannon H ∈ [0,1]
    EntropyRouting          — softmax(attn + alpha*g(H)) with scale-back W*N

Design rationale (see docs/PLAN.md §4):
- We use Linear(D, C) NOT Linear(D,1)+sigmoid.
  Binary sigmoid gives ∂H/∂p|_{p=0.5} = 0 → zero gradient at init → head never trains.
  Multi-class softmax at uniform init has non-zero gradient everywhere.
- Works correctly for C = 2 (binary), 3 (RCC), 4 (Camelyon+).
- temperature > 1 softens the predicted distribution → entropy spans [0,1] better.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
class MultiClassEntropyHead(nn.Module):
    """Predict per-instance class distribution and its normalized entropy.

    Args:
        in_dim:      input feature dimension D
        n_classes:   number of classes C (≥ 2)
        temperature: τ > 0; softmax temperature.  τ > 1 → softer probs → entropy
                     stays away from 0 at init.  Recommended: 1.0–2.0.
        eps:         numerical stability for log

    Input:  x  [B, N, D]  (or [N, D] — auto-batched)
    Output:
        logits  [B, N, C]
        probs   [B, N, C]   softmax(logits / τ)
        entropy [B, N, 1]   −Σ p·log(p) / log(C)  ∈ [0, 1]
    """

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        temperature: float = 2.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        if n_classes < 2:
            raise ValueError(f"n_classes must be ≥ 2, got {n_classes}")
        self.n_classes  = n_classes
        self.temperature = temperature
        self.eps         = eps
        self.log_C       = math.log(n_classes)
        self.fc          = nn.Linear(in_dim, n_classes)

    def forward(self, x: torch.Tensor):
        squeezed = x.dim() == 2
        if squeezed:
            x = x.unsqueeze(0)              # [N,D] → [1,N,D]

        logits  = self.fc(x)                                                  # [B,N,C]
        probs   = F.softmax(logits / self.temperature, dim=-1)                # [B,N,C]
        entropy = -(probs * torch.log(probs + self.eps)).sum(-1, keepdim=True) \
                  / self.log_C                                                 # [B,N,1]

        if squeezed:
            logits  = logits.squeeze(0)
            probs   = probs.squeeze(0)
            entropy = entropy.squeeze(0)

        return logits, probs, entropy

    def extra_repr(self) -> str:
        return (f"in_dim={self.fc.in_features}, n_classes={self.n_classes}, "
                f"tau={self.temperature}")


# ─────────────────────────────────────────────────────────────────────────────
class EntropyRouting(nn.Module):
    """Entropy-guided soft routing: reweights N items using attn + entropy.

    Formula
    -------
        g(H) = H                       if entropy_mode == "linear"
             = 4·H·(1−H)              if entropy_mode == "parabola"

        score  = attn_logits + α·g(H)
        W      = softmax(score, dim=N)          # Σ W = 1 over N
        scale  = clamp(W·N, w_min, w_max)       # E[scale] ≈ 1
        x_rw   = x · scale

    "parabola" mode is non-monotonic: suppresses both very confident items AND
    artifact/OOD items with suspiciously high entropy (H→1), peaking at H=0.5.
    Use "linear" for most experiments; "parabola" for Camelyon+ slides with
    background/artifact patches.

    This module has NO learned parameters.  All parameters live in the upstream
    MultiClassEntropyHead (and the optional attention head in IERPatch).

    Args:
        alpha:        entropy injection strength (≥ 0)
        entropy_mode: "linear" or "parabola"
        w_min, w_max: clamp bounds for scale factor

    Input:
        x            [B, N, D]
        entropy      [B, N, 1]    from MultiClassEntropyHead
        attn_logits  [B, N, 1]    optional; zeros if None

    Output:
        x_rw   [B, N, D]
        W      [B, N, 1]   soft weights (Σ=1 over N)
        scale  [B, N, 1]   W·N after clamp (E≈1)
    """

    def __init__(
        self,
        alpha: float = 0.5,
        entropy_mode: str = "linear",
        w_min: float = 0.5,
        w_max: float = 2.0,
    ):
        super().__init__()
        assert entropy_mode in ("linear", "parabola"), \
            f"entropy_mode must be 'linear' or 'parabola', got {entropy_mode!r}"
        self.alpha        = alpha
        self.entropy_mode = entropy_mode
        self.w_min        = w_min
        self.w_max        = w_max

    def forward(
        self,
        x:           torch.Tensor,               # [B, N, D]
        entropy:     torch.Tensor,               # [B, N, 1]
        attn_logits: torch.Tensor | None = None, # [B, N, 1]  or None
    ):
        B, N, D = x.shape

        if attn_logits is None:
            attn_logits = x.new_zeros(B, N, 1)

        if self.entropy_mode == "linear":
            h_score = entropy
        else:                                    # parabola
            h_score = 4.0 * entropy * (1.0 - entropy)

        score = attn_logits + self.alpha * h_score   # [B,N,1]
        W     = F.softmax(score, dim=1)              # [B,N,1], Σ over N = 1
        scale = (W * N).clamp(self.w_min, self.w_max)
        x_rw  = x * scale

        return x_rw, W, scale

    def extra_repr(self) -> str:
        return (f"alpha={self.alpha}, mode={self.entropy_mode!r}, "
                f"w=[{self.w_min}, {self.w_max}]")
