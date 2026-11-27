"""Candidate E v2 calibration-aware classification loss."""

from __future__ import annotations

import math
import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F


class CandidateELoss(nn.Module):
    """Cross-entropy with entropy and maximum-confidence regularization."""

    def __init__(
        self,
        label_smoothing: float = 0.0,
        lambda_ent: float = 0.0,
        lambda_margin: float = 0.0,
        max_confidence_threshold: float = 0.95,
    ) -> None:
        super().__init__()
        self.label_smoothing = self._validate_scalar(
            "label_smoothing", label_smoothing, lower=0.0, upper=1.0
        )
        self.lambda_ent = self._validate_scalar("lambda_ent", lambda_ent, lower=0.0)
        self.lambda_margin = self._validate_scalar(
            "lambda_margin", lambda_margin, lower=0.0
        )
        self.max_confidence_threshold = self._validate_scalar(
            "max_confidence_threshold",
            max_confidence_threshold,
            lower=0.0,
            upper=1.0,
            lower_inclusive=False,
        )

    @staticmethod
    def _validate_scalar(
        name: str,
        value: float,
        *,
        lower: float,
        upper: float | None = None,
        lower_inclusive: bool = True,
    ) -> float:
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"{name} must be a real number")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if lower_inclusive:
            lower_valid = value >= lower
            lower_symbol = ">="
        else:
            lower_valid = value > lower
            lower_symbol = ">"
        if not lower_valid:
            raise ValueError(f"{name} must be {lower_symbol} {lower}")
        if upper is not None and value >= upper:
            raise ValueError(f"{name} must be < {upper}")
        return value

    @staticmethod
    def _validate_inputs(logits: torch.Tensor, targets: torch.Tensor) -> None:
        if not isinstance(logits, torch.Tensor):
            raise TypeError("logits must be a torch.Tensor")
        if not logits.is_floating_point():
            raise TypeError("logits must have a floating-point dtype")
        if logits.ndim != 2:
            raise ValueError("logits must have shape [B, C]")
        batch_size, num_classes = logits.shape
        if batch_size < 1 or num_classes < 2:
            raise ValueError("logits must have shape [B, C] with B >= 1 and C >= 2")
        if not torch.isfinite(logits).all().item():
            raise ValueError("logits must contain only finite values")

        if not isinstance(targets, torch.Tensor):
            raise TypeError("targets must be a torch.Tensor")
        integer_dtypes = {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }
        if targets.dtype not in integer_dtypes:
            raise TypeError("targets must have an integer dtype")
        if targets.ndim != 1 or targets.shape[0] != batch_size:
            raise ValueError("targets must have shape [B]")
        if targets.device != logits.device:
            raise ValueError("logits and targets must be on the same device")
        if torch.any(targets < 0).item() or torch.any(targets >= num_classes).item():
            raise ValueError("targets must contain valid class indices")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute the Candidate E v2 loss and scalar diagnostics."""
        self._validate_inputs(logits, targets)
        targets = targets.to(dtype=torch.long)

        ce_loss = F.cross_entropy(
            logits,
            targets,
            label_smoothing=self.label_smoothing,
        )
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        entropy = -(probs * log_probs).sum(dim=-1).mean()
        normalized_entropy = (entropy / math.log(logits.shape[-1])).clamp(0.0, 1.0)
        entropy_penalty = (1.0 - normalized_entropy).clamp_min(0.0)
        roundoff_tolerance = 4 * torch.finfo(logits.dtype).eps
        entropy_penalty = torch.where(
            entropy_penalty <= roundoff_tolerance,
            torch.zeros_like(entropy_penalty),
            entropy_penalty,
        )
        weighted_entropy_penalty = entropy_penalty * self.lambda_ent

        max_confidence = probs.amax(dim=-1)
        margin_excess = F.relu(max_confidence - self.max_confidence_threshold)
        margin_penalty = margin_excess.square().mean()
        weighted_margin_penalty = margin_penalty * self.lambda_margin
        margin_violation_rate = (margin_excess > 0).to(logits.dtype).mean()
        max_confidence_mean = max_confidence.mean()

        cal_penalty = weighted_entropy_penalty + weighted_margin_penalty
        total_loss = ce_loss + cal_penalty

        return {
            "total_loss": total_loss,
            "ce_loss": ce_loss,
            "entropy": entropy,
            "normalized_entropy": normalized_entropy,
            "entropy_penalty": entropy_penalty,
            "weighted_entropy_penalty": weighted_entropy_penalty,
            "margin_penalty": margin_penalty,
            "weighted_margin_penalty": weighted_margin_penalty,
            "margin_violation_rate": margin_violation_rate,
            "max_confidence_mean": max_confidence_mean,
            "cal_penalty": cal_penalty,
        }
