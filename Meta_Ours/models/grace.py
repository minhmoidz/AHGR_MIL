"""
grace.py — GRACE v1.1 leave-one-out JS reliability head.

Phase A is training-only: compute group evidence, a bag-consistent
leave-one-out disagreement target, and uncertainty diagnostics/loss.  It does
not alter slide aggregation or downstream logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_grace_embedding_routing(h_all: torch.Tensor,
                                  alpha: torch.Tensor,
                                  beta: float | torch.Tensor):
    """Apply residual GRACE reliability routing to group embeddings.

    Args:
        h_all: Group embeddings, shape [1, G, D].
        alpha: Reliability weights, shape [G], sum approximately 1.
        beta: Routing strength in [0, 1]. beta=0 is identity; uniform alpha is
            identity for any beta because scale = G * alpha = 1.

    Returns:
        routed_h_all: Tensor with the same shape as h_all.
        diagnostics: Scale statistics for logging.
    """
    if h_all.dim() != 3 or h_all.shape[0] != 1:
        raise ValueError(f"Expected h_all shape [1,G,D], got {h_all.shape}")
    G = h_all.shape[1]
    if alpha.dim() != 1 or alpha.shape[0] != G:
        raise ValueError(f"Expected alpha shape [{G}], got {alpha.shape}")

    alpha = alpha.to(device=h_all.device, dtype=h_all.dtype)
    beta_t = torch.as_tensor(beta, device=h_all.device, dtype=h_all.dtype).clamp(0.0, 1.0)
    scale = float(G) * alpha
    routed = (1.0 - beta_t) * h_all + beta_t * (h_all * scale.view(1, G, 1))
    diagnostics = {
        "routing_scale_min": scale.min().detach(),
        "routing_scale_max": scale.max().detach(),
        "routing_scale_mean": scale.mean().detach(),
        "routing_scale_std": scale.std(unbiased=False).detach(),
    }
    return routed, diagnostics


class GraceLOOJSHead(nn.Module):
    """Group leave-one-out JS reliability head for GRACE v1.1 Phase A."""

    def __init__(
        self,
        embed_dim: int = 512,
        n_classes: int = 2,
        tau: float = 1.0,
        alpha_floor: float = 0.1,
        eps: float = 1e-8,
    ):
        super().__init__()
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {n_classes}")
        if tau <= 0:
            raise ValueError(f"tau must be > 0, got {tau}")
        if not (0.0 <= alpha_floor < 1.0):
            raise ValueError(f"alpha_floor must be in [0, 1), got {alpha_floor}")

        self.embed_dim = embed_dim
        self.n_classes = n_classes
        self.tau = tau
        self.alpha_floor = alpha_floor
        self.eps = eps

        self.group_head = nn.Linear(embed_dim, n_classes)
        self.unc_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 1),
        )

    def _safe_probs(self, probs: torch.Tensor) -> torch.Tensor:
        probs = probs.clamp_min(self.eps)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(self.eps)

    def _loo_js_target(self, probs: torch.Tensor) -> torch.Tensor:
        """Return per-group JS(probs_k, mean_{j!=k} probs_j), shape [G]."""
        G = probs.shape[0]
        if G <= 1:
            return probs.new_zeros((G,))

        probs = self._safe_probs(probs)
        teacher = (probs.sum(dim=0, keepdim=True) - probs) / float(G - 1)
        teacher = self._safe_probs(teacher)
        mixture = self._safe_probs(0.5 * (probs + teacher))

        kl_group = (probs * (probs.log() - mixture.log())).sum(dim=-1)
        kl_teacher = (teacher * (teacher.log() - mixture.log())).sum(dim=-1)
        return 0.5 * (kl_group + kl_teacher)

    def _normalize(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = values.mean()
        std = values.std(unbiased=False)
        norm = (values - mean) / std.clamp_min(self.eps)
        return norm, mean, std

    def _alpha_from_uncertainty(self, unc: torch.Tensor, control: str) -> torch.Tensor:
        G = unc.shape[0]
        if G == 0:
            return unc

        if control == "uniform":
            return torch.full_like(unc, 1.0 / float(G))
        if control == "random_reliability":
            scores = -torch.rand_like(unc) / self.tau
        elif control == "reversed_reliability":
            scores = unc / self.tau
        else:
            scores = -unc / self.tau

        alpha_rel = F.softmax(scores, dim=0)
        return self.alpha_floor / float(G) + (1.0 - self.alpha_floor) * alpha_rel

    def forward(self, h_all: torch.Tensor, label: torch.Tensor, control: str = "none") -> dict:
        """Compute GRACE Phase A losses and diagnostics.

        Args:
            h_all: group embeddings, shape [1, G, D] or [G, D].
            label: slide label tensor, shape [1].
            control: diagnostics/loss control mode. Phase A controls do not
                affect downstream slide logits.
        """
        if control not in {
            "none", "random_reliability", "reversed_reliability", "uniform", "no_unc_loss",
        }:
            raise ValueError(f"Unknown GRACE control: {control}")

        if h_all.dim() == 3:
            if h_all.shape[0] != 1:
                raise ValueError(f"Expected batch size 1 for h_all, got {h_all.shape}")
            h = h_all.squeeze(0)
        elif h_all.dim() == 2:
            h = h_all
        else:
            raise ValueError(f"Expected h_all shape [1,G,D] or [G,D], got {h_all.shape}")

        h = h.float()
        G = h.shape[0]
        group_logits = self.group_head(h)                       # [G, C]
        group_probs = F.softmax(group_logits, dim=-1)            # [G, C]
        base_logits = group_logits.mean(dim=0, keepdim=True)     # [1, C]
        loss_base = F.cross_entropy(base_logits, label)

        raw_unc = self.unc_head(h).squeeze(-1)                   # [G]
        unc = F.softplus(raw_unc) + self.eps
        alpha = self._alpha_from_uncertainty(unc.detach(), control)

        target = self._loo_js_target(group_probs)
        target_detached = target.detach()
        single_group = int(G <= 1)

        target_norm, target_mean, target_std = self._normalize(target_detached)
        unc_norm, unc_mean, unc_std = self._normalize(unc)
        target_flat = int((G <= 1) or (target_std.detach() < max(self.eps, 1e-6)))

        if target_flat or control == "no_unc_loss":
            loss_unc = loss_base.new_zeros(())
        else:
            loss_unc = F.smooth_l1_loss(unc_norm, target_norm)

        alpha_safe = alpha.clamp_min(self.eps)
        alpha_entropy = -(alpha_safe * alpha_safe.log()).sum()
        alpha_effective_groups = torch.exp(alpha_entropy)

        nan_count = torch.stack([
            torch.isnan(group_logits).sum().float(),
            torch.isnan(group_probs).sum().float(),
            torch.isnan(target).sum().float(),
            torch.isnan(unc).sum().float(),
            torch.isnan(alpha).sum().float(),
        ]).sum()

        return {
            "loss_base": loss_base,
            "loss_unc": loss_unc,
            "group_logits": group_logits,
            "group_probs": group_probs,
            "group_unc": unc,
            "group_alpha": alpha,
            "target": target_detached,
            "target_mean": target_mean.detach(),
            "target_std": target_std.detach(),
            "unc_mean": unc_mean.detach(),
            "unc_std": unc_std.detach(),
            "alpha_min": alpha.min().detach(),
            "alpha_max": alpha.max().detach(),
            "alpha_entropy": alpha_entropy.detach(),
            "alpha_effective_groups": alpha_effective_groups.detach(),
            "nan_count": nan_count.detach(),
            "single_group_skip_count": single_group,
            "target_flat_count": target_flat,
        }
