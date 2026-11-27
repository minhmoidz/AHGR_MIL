"""
rggs.py — Reliability-Gated Group Selection (RGGS v0).

Replaces AHGR's heuristic entropy reweighting with a LEARNED soft gate over
canonical coordinate groups, trained by an auxiliary sufficiency–exclusion
objective (strategy: RESEARCH_STRATEGY_V2.md §3):

    gate logits  z_g = MLP([h_g ; û_g])          per group
    gates        g   = sigmoid(z / temp) ∈ (0,1)^G
    keep pool    k   = Σ_g g·h_g / Σ_g g       [1, D]
    drop pool    d   = Σ_g (1−g)·h_g / Σ_g (1−g)
    sel head     W_s : pooled vector → class logits

Losses (assembled in core_ours.train_function):
    L_suf   = CE(W_s(k), y) + relu(τ − p_y(k))            kept evidence must suffice
    L_exc   = relu(p_y(W_s(d)) − δ)                       dropped evidence must not decide
    L_budget= mean(g)                                      sparsity pressure
    total   = λ_s·L_suf + λ_e·L_exc + λ_b·L_budget

v0 design decisions (frozen for E2 signal check):
  - The module is AUXILIARY-ONLY: it never modifies the main aggregation path.
    Whether learned selection helps is measured first; aggregation changes are
    deferred to E3/E4 (see strategy doc §4).
  - Uncertainty û_g comes from a private MultiClassEntropyHead on h,
    detached when rggs_detach_uncertainty=True so the main encoder cannot
    trivially minimise the exclusion term by gaming the uncertainty readout.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.entropy_routing import MultiClassEntropyHead


class RGGSModule(nn.Module):
    """Reliability-gated soft selection over G group embeddings.

    Args:
        embed_dim:   D of group embeddings h_g.
        n_classes:   C.
        hidden_dim:  gate MLP width.
        temperature: sigmoid temperature for gate sharpness (>1 = softer).
        tau:         sufficiency confidence target τ ∈ (0,1).
        delta:       exclusion margin δ ∈ (0,1).
        use_uncertainty: if False, gate sees only h_g (E3 ablation arm).
        detach_uncertainty: stop-gradient on the uncertainty branch.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        n_classes: int = 2,
        hidden_dim: int = 128,
        temperature: float = 1.0,
        tau: float = 0.9,
        delta: float = 0.3,
        use_uncertainty: bool = True,
        detach_uncertainty: bool = True,
        h_floor: float = 0.1,
    ):
        super().__init__()
        self.n_classes = n_classes
        self.temperature = temperature
        self.tau = tau
        self.delta = delta
        self.use_uncertainty = use_uncertainty
        self.detach_uncertainty = detach_uncertainty
        self.h_floor = h_floor

        in_dim = embed_dim + (n_classes if use_uncertainty else 0)
        self.gate = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.sel_head = nn.Linear(embed_dim, n_classes)
        self.uncertainty_head = (
            MultiClassEntropyHead(embed_dim, n_classes, temperature=2.0)
            if use_uncertainty else None
        )

    def gates(self, h: torch.Tensor) -> torch.Tensor:
        """Compute gates g ∈ (0,1)^G from stacked groups h [B, G, D]."""
        if self.use_uncertainty and self.uncertainty_head is not None:
            u_in = h.detach() if self.detach_uncertainty else h
            _, probs, _ = self.uncertainty_head(u_in)      # [B, G, C]
            z_in = torch.cat([h, probs], dim=-1)
        else:
            z_in = h
        return torch.sigmoid(self.gate(z_in) / self.temperature).squeeze(-1)  # [B, G]

    @staticmethod
    def _masked_pool(h: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """w-weighted mean pooling over groups: [B,G,D]×[B,G] → [B,D]."""
        return (w.unsqueeze(-1) * h).sum(dim=1) / (w.sum(dim=1, keepdim=True) + eps)

    def forward(self, h: torch.Tensor):
        """
        Args:
            h: [1, G, embed_dim] stacked group embeddings.

        Returns:
            aux dict:
                gates      [1, G]
                keep_pool  [1, D]
                drop_pool  [1, D]
                keep_logits  [1, C]
                drop_logits  [1, C]
                group_entropy [1, G] (normalized; zeros when use_uncertainty=False)
        """
        g = self.gates(h)                                   # [1, G]
        keep = self._masked_pool(h.float(), g)
        drop = self._masked_pool(h.float(), 1.0 - g)
        if self.uncertainty_head is not None:
            u_in = h.detach() if self.detach_uncertainty else h
            _, _, H = self.uncertainty_head(u_in)
            group_entropy = H.squeeze(-1).float()           # [1, G]
        else:
            group_entropy = torch.zeros(1, h.shape[1], device=h.device)
        return {
            "gates": g,
            "keep_pool": keep,
            "drop_pool": drop,
            "keep_logits": self.sel_head(keep),
            "drop_logits": self.sel_head(drop),
            "group_entropy": group_entropy,
        }

    def losses(self, aux: dict, label: torch.Tensor,
               lambda_floor: float = 0.0,
               target_frac: float | None = None) -> dict:
        """Assemble RGGS auxiliary losses from forward() output.

        label: [B] long. Returns scalar loss terms (float32) + diagnostics.
        lambda_floor > 0 adds an entropy-floor penalty on the uncertainty
        readout: relu(h_floor − H_g). Evidence base: the historical AHGR heads
        collapse to median H ≈ 0.004 (all canonical hier folds), making any
        entropy-derived signal uninformative.
        target_frac: if set, the budget term becomes a TWO-SIDED attraction
        |mean(g) − target_frac| instead of one-sided ℓ1. Evidence base: E2-v1
        collapsed every gate to 0 (ℓ1 + exclusion, with a warm-started
        backbone whose CE ≈ 0 offers no counter-pressure).
        """
        gates = aux["gates"]
        keep_logits = aux["keep_logits"].float()
        drop_logits = aux["drop_logits"].float()

        l_suf_ce = F.cross_entropy(keep_logits, label)

        keep_py = F.softmax(keep_logits, dim=-1).gather(
            1, label.view(-1, 1)).squeeze(1)                # [B]
        l_suf_hinge = F.relu(self.tau - keep_py).mean()

        drop_py = F.softmax(drop_logits, dim=-1).gather(
            1, label.view(-1, 1)).squeeze(1)
        l_exc = F.relu(drop_py - self.delta).mean()

        if target_frac is not None:
            l_budget = (gates.mean() - float(target_frac)).abs()
        else:
            l_budget = gates.mean()

        l_floor = torch.zeros((), device=gates.device)
        if lambda_floor > 0 and self.uncertainty_head is not None:
            l_floor = F.relu(self.h_floor - aux["group_entropy"]).mean()

        total = (l_suf_ce + l_suf_hinge + l_exc + l_budget
                 + lambda_floor * l_floor)
        out = {
            "rggs_total": total,
            "rggs_l_suf_ce": l_suf_ce,
            "rggs_l_suf_hinge": l_suf_hinge,
            "rggs_l_exc": l_exc,
            "rggs_l_budget": l_budget,
            "rggs_l_floor": l_floor.detach(),
            "rggs_H_mean": aux.get(
                "group_entropy",
                torch.zeros_like(gates),
            ).mean().detach(),
            "rggs_gate_mean": gates.mean().detach(),
            "rggs_gate_std": (
                gates.std().detach() if gates.numel() > 1
                else torch.zeros((), device=gates.device)
            ),
        }
        return out
