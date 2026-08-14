"""Calibration-Constrained Loss Module for WSI MIL (Candidate E).

This module implements CalibrationConstrainedLoss (CandidateELoss),
which combines Task Cross-Entropy with:
1. An entropy penalty (controlled by lambda_ent) to prevent probability saturation.
2. A target confidence margin constraint (controlled by lambda_margin).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CandidateELoss(nn.Module):
    """Loss function penalizing overconfidence and probability saturation in MIL models."""

    def __init__(
        self,
        label_smoothing: float = 0.05,
        lambda_ent: float = 0.1,
        lambda_margin: float = 1.0, # Equivalent to alpha_cal * 10.0 in old code
        max_confidence_threshold: float = 0.95,
    ) -> None:
        super().__init__()
        self.label_smoothing = label_smoothing
        self.lambda_ent = lambda_ent
        self.lambda_margin = lambda_margin
        self.max_confidence_threshold = max_confidence_threshold
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute task loss and calibration penalty.

        Args:
            logits: Model logits of shape (batch_size, n_classes).
            targets: Class labels of shape (batch_size,).

        Returns:
            Dictionary with 'total_loss', 'ce_loss', 'ent_penalty', 'margin_penalty'.
        """
        task_loss = self.ce_loss(logits, targets)
        probs = F.softmax(logits, dim=-1)

        # 1. Entropy penalty to prevent overconfidence (saturation)
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -torch.sum(probs * log_probs, dim=-1).mean()
        max_entropy = math.log(probs.size(-1))
        norm_entropy = entropy / max_entropy
        entropy_penalty = 1.0 - norm_entropy  # High when model is overconfident

        # 2. Maximum confidence margin penalty
        max_probs, _ = torch.max(probs, dim=-1)
        margin_violations = F.relu(max_probs - self.max_confidence_threshold)
        margin_penalty = torch.mean(margin_violations ** 2)

        total_cal_penalty = (self.lambda_ent * entropy_penalty) + (self.lambda_margin * margin_penalty)
        total_loss = task_loss + total_cal_penalty

        return {
            "total_loss": total_loss,
            "ce_loss": task_loss,
            "cal_penalty": total_cal_penalty,
            "ent_penalty": entropy_penalty,
            "margin_penalty": margin_penalty,
            "entropy": entropy,
        }
