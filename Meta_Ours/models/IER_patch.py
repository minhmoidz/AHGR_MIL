"""
IER-Patch: Intra-group Entropy Reweighting at patch level.
Part of HIER-MIL (Hierarchical Intra/Inter-group Entropy Reweighting MIL).

Applied BEFORE IMM_block on raw patch features [1, n_patches, in_dim].

Uses MultiClassEntropyHead + EntropyRouting (NOT binary sigmoid).

Auxiliary loss (bag-level, not per-patch BCE):
    pooled_patch_logits = mean_over_patches(patch_logits)   per group
    → caller stacks across groups → mean → CE(pooled, slide_label)

Design notes (docs/PLAN.md §Coding constraints):
- If enabled=False, output is logically identical to baseline (no change).
- Shape comments on every tensor.
- Unit-tested in tests/smoke_test_hier.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.entropy_routing import MultiClassEntropyHead, EntropyRouting


class IERPatch(nn.Module):
    """Intra-group Entropy Reweighting at patch level.

    For each group g (one call per group in the GMMamba pipeline):
        1. Compute per-patch multi-class entropy via MultiClassEntropyHead.
        2. Compute attention logits via a lightweight MLP.
        3. Route patches using EntropyRouting → reweighted features.
        4. Pool patch logits (mean or weighted-mean) for auxiliary CE loss.

    Args:
        in_dim:         D  — raw patch feature dim (e.g. 1536 for UNI2-h)
        n_classes:      C  — must match dataset task (2/3/4)
        alpha:          entropy injection strength; 0 = standard attention
        temperature:    τ for entropy head softmax (recommend 2.0)
        entropy_mode:   "linear" or "parabola"
        w_min, w_max:   clamp bounds for routing scale
        aux_pool:       "mean" or "weighted" — how to pool patch logits
        detach_entropy: stop gradient through entropy (ablation only)
        enabled:        False → strict pass-through (output == input)
    """

    def __init__(
        self,
        in_dim:          int,
        n_classes:       int,
        alpha:           float = 0.5,
        temperature:     float = 2.0,
        entropy_mode:    str   = "linear",
        w_min:           float = 0.5,
        w_max:           float = 2.0,
        aux_pool:        str   = "mean",
        detach_entropy:  bool  = False,
        enabled:         bool  = True,
        use_random_routing: bool = False,
    ):
        super().__init__()
        self.enabled            = enabled
        self.use_random_routing = use_random_routing
        self.detach_entropy = detach_entropy
        self.aux_pool       = aux_pool
        self.n_classes      = n_classes

        self.entropy_head = MultiClassEntropyHead(in_dim, n_classes, temperature)

        # Lightweight attention logit head (ABMIL convention: Tanh bottleneck)
        self.attention = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        self.routing = EntropyRouting(alpha, entropy_mode, w_min, w_max)

    # ------------------------------------------------------------------
    def forward(
        self,
        x:           torch.Tensor,  # [B, N, D]  or [N, D]  (B=1 in GMMamba loop)
        return_aux:  bool = True,
    ):
        """
        Returns:
            x_rw [B, N, D]   entropy-reweighted features (same shape as x)
            aux  dict | None  (None when not return_aux or not enabled)

        aux keys:
            patch_logits          [B, N, C]
            patch_probs           [B, N, C]
            patch_entropy         [B, N, 1]   ∈ [0, 1]
            patch_weights         [B, N, 1]   routing weights (Σ=1)
            patch_scale           [B, N, 1]   W·N after clamp
            pooled_patch_logits   [B, C]      for CE aux loss
        """
        if not self.enabled:
            return (x, None) if return_aux else x

        # ── ensure 3-D ─────────────────────────────────────────────────
        added_batch = x.dim() == 2
        if added_batch:
            x = x.unsqueeze(0)              # [N,D] → [1,N,D]

        B, N, D = x.shape

        # ── entropy ────────────────────────────────────────────────────
        patch_logits, patch_probs, patch_entropy = self.entropy_head(x)
        # patch_logits  [B, N, C]
        # patch_entropy [B, N, 1]

        # ── attention logits ───────────────────────────────────────────
        attn_logits = self.attention(x)     # [B, N, 1]

        # ── routing ────────────────────────────────────────────────────
        ent = patch_entropy.detach() if self.detach_entropy else patch_entropy
        if self.use_random_routing:
            ent = torch.rand_like(ent)
        x_rw, W, scale = self.routing(x, ent, attn_logits)
        # x_rw  [B, N, D]
        # W     [B, N, 1]
        # scale [B, N, 1]

        if added_batch:
            x_rw = x_rw.squeeze(0)         # back to [N, D] if input was 2-D

        if not return_aux:
            return x_rw

        # ── pooled logits for auxiliary CE loss ───────────────────────
        # Bag-level prediction from this group's patches.
        # NOT per-patch BCE — avoids label noise for non-tumour groups.
        if self.aux_pool == "weighted":
            # W: [B, N, 1],  patch_logits: [B, N, C]
            pooled = (W * patch_logits).sum(dim=1)   # [B, C]
        else:
            pooled = patch_logits.mean(dim=1)         # [B, C]  — default

        aux = dict(
            patch_logits=patch_logits,        # [B, N, C]
            patch_probs=patch_probs,          # [B, N, C]
            patch_entropy=patch_entropy,      # [B, N, 1]
            patch_weights=W,                  # [B, N, 1]
            patch_scale=scale,                # [B, N, 1]
            pooled_patch_logits=pooled,       # [B, C]
        )
        return x_rw, aux

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (f"n_classes={self.n_classes}, enabled={self.enabled}, "
                f"aux_pool={self.aux_pool!r}, detach_entropy={self.detach_entropy}")
