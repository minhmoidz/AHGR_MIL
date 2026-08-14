#!/usr/bin/env python3
"""Unit test for Candidate E Calibration-Constrained & Group-Disagreement Loss."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

ROOT = Path("/home/minhtt/Gmmamba_ours")
sys.path.insert(0, str(ROOT / "Meta_Ours"))

from models.calibration_loss import CandidateELoss, CalibrationConstrainedLoss, GroupDisagreementLoss


def test_candidate_e_loss():
    print("Testing Candidate E Loss modules...")

    # 1. Test CalibrationConstrainedLoss
    cal_criterion = CalibrationConstrainedLoss(alpha_cal=0.1)
    logits = torch.randn(8, 2, requires_grad=True)
    targets = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1])

    res = cal_criterion(logits, targets)
    assert "total_loss" in res
    assert "ce_loss" in res
    assert "cal_penalty" in res

    loss = res["total_loss"]
    loss.backward()
    assert logits.grad is not None
    print(f"  [PASS] CalibrationConstrainedLoss: total_loss={loss.item():.4f}, ce={res['ce_loss'].item():.4f}, cal_penalty={res['cal_penalty'].item():.4f}")

    # 2. Test GroupDisagreementLoss
    dis_criterion = GroupDisagreementLoss(alpha_dis=0.05)
    group_logits = torch.randn(10, 2, requires_grad=True)  # 10 groups, 2 classes
    dis_loss = dis_criterion(group_logits)
    dis_loss.backward()
    assert group_logits.grad is not None
    print(f"  [PASS] GroupDisagreementLoss: dis_loss={dis_loss.item():.4f}")

    # 3. Test Unified CandidateELoss
    unified = CandidateELoss(alpha_cal=0.1, alpha_dis=0.05)
    logits_u = torch.randn(4, 2, requires_grad=True)
    targets_u = torch.tensor([0, 1, 1, 0])
    group_logits_u = torch.randn(4, 10, 2, requires_grad=True)  # Batch=4, 10 groups, 2 classes

    res_u = unified(logits_u, targets_u, group_logits_u)
    total_u = res_u["total_loss"]
    total_u.backward()
    assert logits_u.grad is not None
    assert group_logits_u.grad is not None
    print(f"  [PASS] CandidateELoss unified forward & backward pass: total_loss={total_u.item():.4f}")
    print("\nALL CANDIDATE E LOSS TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    test_candidate_e_loss()
