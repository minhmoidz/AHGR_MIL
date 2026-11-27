"""
cggr/features.py — Causally-separated group-content features z_g for CGGR.

z_g = [mean, max, std] over each group's FROZEN instance embeddings h_i,
deliberately excluding all within-model uncertainty statistics (entropy,
gating, attention). This is the causal-separation constraint of CGGR.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def group_content_features(H: torch.Tensor) -> torch.Tensor:
    """Compute z_g per group from stacked group embeddings.

    Args:
        H: [1, G, D] — group embeddings (already produced by the IMM forward,
           batch size 1 per the canonical bag contract).

    Returns:
        z: [G, 3*D] — mean / max / std (ddof=0) over the group's instances.
           Note: H rows ARE the group-level embeddings; the mean/max/std
           statistics are defined over the G groups of one slide (the unit the
           router ranks). For per-instance group statistics, call with the raw
           per-group feature tensors instead (see make_zg_from_groups).
    """
    if H.dim() == 3:
        H = H[0]  # [G, D]
    if H.dim() != 2:
        raise ValueError(f"expected [G, D] or [1, G, D], got {tuple(H.shape)}")
    G, D = H.shape
    mean = H.mean(dim=0, keepdim=True)          # [1, D]
    maxv = H.max(dim=0, keepdim=True).values    # [1, D]
    std = H.std(dim=0, unbiased=False, keepdim=True)  # [1, D]
    z = torch.cat([mean, maxv, std], dim=-1)    # [1, 3*D]
    return z.expand(G, 3 * D)


def make_zg_from_groups(feat_groups: list[torch.Tensor],
                        expected_dim: int = 1536) -> torch.Tensor:
    """Build z_g per group from raw per-group frozen feature tensors.

    Args:
        feat_groups: list of [1, N_g, D] frozen instance features, one per group.
        expected_dim: D (embedding dim of the frozen features).

    Returns:
        z: [G, 3*D] — per-group content features (mean/max/std over instances).
    """
    zs = []
    for fg in feat_groups:
        f = fg.float()                        # [1, N_g, D]
        if f.dim() == 3:
            f = f[0]                          # [N_g, D]
        if f.shape[-1] != expected_dim:
            raise ValueError(
                f"expected feature dim {expected_dim}, got {f.shape[-1]}")
        mean = f.mean(dim=0)                  # [D]
        maxv = f.max(dim=0).values            # [D]
        std = f.std(dim=0, unbiased=False)    # [D]  (singleton group -> 0)
        zs.append(torch.cat([mean, maxv, std], dim=-1))  # [3*D]
    return torch.stack(zs, dim=0)             # [G, 3*D]


def normalize_features(z: torch.Tensor, mu: torch.Tensor,
                       std: torch.Tensor) -> torch.Tensor:
    """Z-score z using training-fold statistics (reused at inference)."""
    return (z - mu) / std.clamp_min(1e-8)


def fit_normalizer(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute training-fold per-dim mean/std over all (slide, group) pairs."""
    return z.mean(dim=0), z.std(dim=0, unbiased=False)
