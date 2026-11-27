"""
cggr/labels.py — Leave-one-out (LOO) marginal contribution labels delta_g.

delta_g = |l(x) - l(x_-g)|  — absolute change in the positive-class pre-softmax
bag logit l(x) when group g's instances are removed from bag x.

Reuses the same forward path as routing-audit v2/v3 (IMM -> AHGR reweight ->
CSS -> ClassMultiMILTransformer) so labels are consistent with the audited
anti-alignment finding (rho ≈ -0.255).
"""
from __future__ import annotations

import torch


@torch.no_grad()
def loo_marginal_contributions(
    H: torch.Tensor,
    w: torch.Tensor,
    sm,
    clm,
    cap: int = 32,
    sample_seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute delta_g for every group in one slide.

    Args:
        H: [1, G, D] group embeddings (pre-reweight).
        w: [1, G] AHGR weight vector.
        sm: CSS super-token model.
        clm: classifier model.
        cap: if G > cap, uniformly sample `cap` groups for label manufacture.
        sample_seed: RNG seed for the group sampling (deterministic).

    Returns:
        (delta, mask): delta [G] LOO marginal |l(x)-l(x_-g)| (0 for unsampled
        groups when G > cap); mask [G] bool indicating labeled groups.
    """
    G = H.shape[1]
    Hd = H.double()
    wd = w.double()

    def bag_logit(Hw: torch.Tensor) -> torch.Tensor:
        x = torch.stack([Hw[:, i:i + 1, :] for i in range(Hw.shape[1])], dim=1)
        sf = sm.stoken_forward(x)
        out = clm(sf)
        return out["logits"][0, 1]  # positive-class pre-softmax logit (scalar)

    # full-bag logit (reweighted by AHGR, same as audit path)
    Hw_full = Hd * wd.unsqueeze(-1)
    l_full = bag_logit(Hw_full)

    delta = torch.zeros(G, dtype=torch.float32)
    mask = torch.zeros(G, dtype=torch.bool)

    groups = list(range(G))
    if G > cap:
        rng = torch.Generator().manual_seed(int(sample_seed or 0))
        groups = torch.randperm(G, generator=rng)[:cap].tolist()

    for gi in groups:
        keep = torch.arange(G) != gi
        Hs = Hd[:, keep, :]
        ws = wd[keep]
        ws = ws / ws.mean().clamp_min(1e-8)
        Hw_s = Hs * ws.unsqueeze(-1)
        l_removed = bag_logit(Hw_s)
        delta[gi] = float(torch.abs(l_full - l_removed))
        mask[gi] = True

    return delta, mask


def normalize_labels_per_fold(delta: torch.Tensor) -> torch.Tensor:
    """Divide labels by the fold's max so labels lie in [0,1] (0 stays 0)."""
    m = delta.max()
    if m > 0:
        return delta / m
    return delta
