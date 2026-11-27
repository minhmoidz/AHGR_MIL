"""
AHGR-Group: Adaptive Hard Group Reweighting (group-level).
Part of HIER-MIL.

Reweights each group embedding h_g by its predictive entropy AFTER IMM,
before CSS aggregation.

Reweighting formula (linear ramp, validated on ESCA v1_temp2):
    H_norm = normalized_shannon_entropy(softmax(phi(h) / tau))  ∈ [0, 1]
    w_g    = clamp(1 + (alpha+beta)*H_norm - beta, w_min, w_max)
    h_g'   = w_g · h_g

    H=0 (easy/confident group) → w = 1 - beta  < 1  (suppress)
    H=1 (hard/uncertain group) → w = 1 + alpha  > 1  (amplify)

Auxiliary loss (pooled, NOT per-group CE):
    Collect z_g = phi(h_g) for all G groups in a slide.
    Pool: pooled_group_logits = mean_g(z_g)   [1, C]
    Loss: CE(pooled_group_logits, slide_label)
    → Avoids broadcasting slide_label to every group individually,
      which is label noise for groups covering normal tissue in a tumour slide.

Changes vs previous version:
    - Added return_aux=True option → rich dict for logging/loss
    - Added entropy_mode ("linear" ramp | "parabola") for g(H) ablation
    - Backward-compatible: return_logits=True still returns (h_prime, z) as before
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.entropy_routing import MultiClassEntropyHead


class AHGRModule(nn.Module):
    """Adaptive Hard Group Reweighting.

    Now supports two modes:
      - "entropy" (default): H_norm = normalized shannon entropy, as before.
      - "learned": H_norm = sigmoid(MLP(h_g)), a learned score trained
        end-to-end with the CE loss. No hard top-k, no separate surrogate.

    Args:
        embed_dim:    dimension of group embedding h_g (512 in GMMamba pipeline)
        n_classes:    C — must match dataset task
        alpha:        hard-group upweight  (w_hard = 1 + alpha)
        beta:         easy-group downweight (w_easy = 1 - beta)
        w_min, w_max: clamp bounds
        temperature:  τ for entropy head softmax
        entropy_mode: "linear" (default, validated) or "parabola"
        enabled:      False → strict pass-through
        router_mode:  "entropy" | "learned" — source of the score H_norm
        use_random_routing: bool = False
        identity_mode: bool = False
    """

    def __init__(
        self,
        embed_dim:    int   = 512,
        n_classes:    int   = 2,
        alpha:        float = 0.5,
        beta:         float = 0.3,
        w_min:        float = 0.5,
        w_max:        float = 2.0,
        temperature:  float = 1.0,
        entropy_mode: str   = "linear",
        enabled:      bool  = True,
        router_mode:  str   = "entropy",
        use_random_routing: bool = False,
        identity_mode: bool = False,
    ):
        super().__init__()
        self.enabled            = enabled
        self.alpha              = alpha
        self.beta               = beta
        self.w_min              = w_min
        self.w_max              = w_max
        self.entropy_mode       = entropy_mode
        self.n_classes          = n_classes
        self.router_mode        = router_mode
        self.use_random_routing = use_random_routing
        self.identity_mode      = identity_mode

        self.entropy_head = MultiClassEntropyHead(embed_dim, n_classes, temperature)

        # Learned router: tiny MLP predicting H_norm ∈ [0,1] from h_g
        if router_mode == "learned":
            self.score_net = nn.Sequential(
                nn.Linear(embed_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 1),
            )
            self._reset_score_net()
        else:
            self.score_net = None

    def _reset_score_net(self):
        for m in self.score_net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    def _compute_weight(self, H_norm: torch.Tensor) -> torch.Tensor:
        """Map H_norm ∈ [0,1] to scalar weight.

        linear  : w = clamp(1 + (α+β)·H − β,  w_min, w_max)
        parabola: g(H) = 4H(1−H), then same ramp formula applied to g(H)
        """
        if self.entropy_mode == "parabola":
            H_eff = 4.0 * H_norm * (1.0 - H_norm)
        else:
            H_eff = H_norm

        w = 1.0 + (self.alpha + self.beta) * H_eff - self.beta
        return w.clamp(self.w_min, self.w_max)

    def _normalize_and_bound(self, w):
        """Mean-normalize across groups, then re-clamp to [w_min, w_max].

        Normalization shifts weights outside the clamp range; the final clamp
        guarantees the documented bound at the point of application (mean is
        then approximately, not exactly, 1).
        """
        if w.shape[1] > 1:
            w = w / w.mean(dim=1, keepdim=True)
        return w.clamp(self.w_min, self.w_max)

    # ------------------------------------------------------------------
    def forward(
        self,
        h:            torch.Tensor,   # [1, G, embed_dim]  (stacked group embeddings)
        return_logits: bool = False,  # compat: return (h_prime, z)
        return_aux:    bool = False,  # new:    return (h_prime, aux_dict)
    ):
        """
        Args:
            h: [1, G, embed_dim]

        Returns (default):
            h_prime [1, G, embed_dim]

        Returns (return_logits=True):
            h_prime, z [1, G, C]
        
        Returns (return_aux=True):
            h_prime, aux dict:
                logits     [1, G, C]
                probs      [1, G, C]
                entropy    [1, G]     H_norm
                weight     [1, G]     w_g normalized
        """
        if not self.enabled:
            if return_aux:
                return h, None
            if return_logits:
                return h, None
            return h

        # MultiClassEntropyHead expects [B, N, D] (e.g. [1, G, embed_dim])
        logits, probs, entropy = self.entropy_head(h)
        # logits:  [1, G, C]
        # probs:   [1, G, C]
        # entropy: [1, G, 1]

        if self.router_mode == "learned":
            # Learned score: sigmoid(MLP(h_g)) ∈ [0,1], trained end-to-end with
            # the CE loss. No hard top-k, no separate surrogate predictor.
            s = self.score_net(h)             # [1, G, 1]
            H_norm = torch.sigmoid(s).squeeze(-1)  # [1, G]
        else:
            H_norm = entropy.squeeze(-1)      # [1, G]

        if self.use_random_routing:
            H_norm = torch.rand_like(H_norm)

        w = self._compute_weight(H_norm)   # [1, G]

        # Normalization + bound: mean ≈ 1 across groups, w ∈ [w_min, w_max]
        # guaranteed at application time.
        w = self._normalize_and_bound(w)

        # Identity control: keep entropy_head logits/aux supervision identical to
        # the learned-routing run, but force the applied group weights to 1 so
        # h_prime == h. aux still reports the ORIGINAL learned w for logging.
        if self.identity_mode:
            w_eff = torch.ones_like(w)
        else:
            w_eff = w

        h_prime = w_eff.unsqueeze(-1) * h     # [1, G, embed_dim]

        if return_aux:
            aux = dict(
                logits=logits,     # [1, G, C]
                probs=probs,       # [1, G, C]
                entropy=H_norm,    # [1, G]
                weight=w,          # [1, G]
            )
            return h_prime, aux

        if return_logits:
            return h_prime, logits

        return h_prime

    # ------------------------------------------------------------------
    def extra_repr(self) -> str:
        return (f"n_classes={self.n_classes}, enabled={self.enabled}, "
                f"alpha={self.alpha}, beta={self.beta}, "
                f"w=[{self.w_min},{self.w_max}], mode={self.entropy_mode!r}")
