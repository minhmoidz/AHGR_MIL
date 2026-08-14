import torch
import torch.nn as nn
import torch.nn.functional as F


class AHGRModule(nn.Module):
    """Attention-Guided Hard Group Reweighting (AHGR-v2).

    Reweights each group representation h_i by its predictive entropy
    before CSS aggregation. Hard groups (high entropy) are upweighted;
    easy groups (low entropy) are downweighted.

    This shifts the CSS max-pool query away from easy groups toward
    diagnostically informative hard groups.

    Args:
        embed_dim:   dimension of h_i (default 512)
        n_classes:   number of slide-level classes
        alpha:       hard-group upweight magnitude  (w_hard = 1 + alpha)
        beta:        easy-group downweight magnitude (w_easy = 1 - beta)
        w_min/w_max: clamp bounds to prevent degenerate weights
        temperature: softmax temperature for entropy sharpening
        enabled:     if False, module is a pass-through (for ablation)
    """

    def __init__(self, embed_dim=512, n_classes=2,
                 alpha=0.5, beta=0.3, w_min=0.5, w_max=2.0,
                 temperature=1.0, enabled=True):
        super().__init__()
        self.enabled = enabled
        self.alpha = alpha
        self.beta = beta
        self.w_min = w_min
        self.w_max = w_max
        self.temperature = temperature
        self.n_classes = n_classes
        # Auxiliary classification head: shared across all groups
        self.phi = nn.Linear(embed_dim, n_classes)

    def forward(self, h, return_logits=False):
        """
        h: [1, 1, embed_dim]
        Returns:
            h_prime: [1, 1, embed_dim]  reweighted group representation
            z:       [1, n_classes]     auxiliary logits (only if return_logits=True)
        """
        if not self.enabled:
            if return_logits:
                return h, None
            return h

        h_flat = h.squeeze(1)                                        # [1, embed_dim]
        z = self.phi(h_flat)                                         # [1, n_classes]

        p = F.softmax(z / self.temperature, dim=-1)                  # [1, n_classes]
        entropy = -(p * torch.log(p + 1e-8)).sum(dim=-1)             # [1]
        log_C = torch.log(torch.tensor(float(self.n_classes), device=h.device))
        H_norm = entropy / log_C                                     # [1], in [0, 1]

        # Linear interpolation: w = 1 + (alpha+beta)*H_norm - beta
        # H_norm=0 (easy): w = 1-beta;  H_norm=1 (hard): w = 1+alpha
        w = (1.0 + (self.alpha + self.beta) * H_norm - self.beta).clamp(self.w_min, self.w_max)
        h_prime = w.view(1, 1, 1) * h                               # [1, 1, embed_dim]

        if return_logits:
            return h_prime, z
        return h_prime
