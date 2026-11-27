import inspect
import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.calibration_loss import CandidateELoss


EXPECTED_KEYS = {
    "total_loss",
    "ce_loss",
    "entropy",
    "normalized_entropy",
    "entropy_penalty",
    "weighted_entropy_penalty",
    "margin_penalty",
    "weighted_margin_penalty",
    "margin_violation_rate",
    "max_confidence_mean",
    "cal_penalty",
}
STALE_SYMBOLS = ("L_dis", "group_logits", "alpha_cal", "alpha_dis", "dis_loss")


def test_defaults_are_exact_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(7, 4, dtype=torch.float64)
    targets = torch.tensor([0, 1, 3, 2, 1, 0, 3])

    output = CandidateELoss()(logits, targets)
    expected = F.cross_entropy(logits, targets)

    assert set(output) == EXPECTED_KEYS
    assert torch.equal(output["ce_loss"], expected)
    assert torch.equal(output["total_loss"], expected)
    assert output["cal_penalty"].item() == 0.0


def test_label_smoothing_changes_ce_as_expected():
    logits = torch.tensor([[8.0, -2.0, -4.0], [-1.0, 5.0, 0.5]])
    targets = torch.tensor([0, 1])

    plain = CandidateELoss()(logits, targets)["ce_loss"]
    smoothed = CandidateELoss(label_smoothing=0.2)(logits, targets)["ce_loss"]

    assert torch.equal(smoothed, F.cross_entropy(logits, targets, label_smoothing=0.2))
    assert smoothed > plain


@pytest.mark.parametrize(("num_classes", "dtype"), [(4, torch.float64), (6, torch.float32)])
def test_uniform_logits_have_zero_entropy_penalty(num_classes, dtype):
    logits = torch.zeros(5, num_classes, dtype=dtype)
    output = CandidateELoss(lambda_ent=2.0)(logits, torch.arange(5) % num_classes)

    assert torch.allclose(
        output["entropy"], torch.tensor(math.log(num_classes), dtype=logits.dtype)
    )
    assert torch.allclose(output["normalized_entropy"], torch.tensor(1.0, dtype=logits.dtype))
    assert output["entropy_penalty"].item() == 0.0
    assert output["weighted_entropy_penalty"].item() == 0.0


def test_saturated_logits_have_higher_entropy_penalty():
    targets = torch.tensor([0, 1])
    moderate = CandidateELoss()(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), targets)
    saturated = CandidateELoss()(torch.tensor([[15.0, -15.0], [-15.0, 15.0]]), targets)

    assert saturated["entropy_penalty"] > moderate["entropy_penalty"]


def test_margin_penalty_zero_below_threshold_and_positive_above():
    loss = CandidateELoss(lambda_margin=1.0, max_confidence_threshold=0.8)
    below = loss(torch.tensor([[0.0, 0.0], [0.3, -0.3]]), torch.tensor([0, 1]))
    above = loss(torch.tensor([[5.0, -5.0], [-5.0, 5.0]]), torch.tensor([0, 1]))

    assert below["margin_penalty"].item() == 0.0
    assert below["margin_violation_rate"].item() == 0.0
    assert above["margin_penalty"].item() > 0.0
    assert above["margin_violation_rate"].item() == 1.0


def test_total_loss_decomposition_is_exact():
    logits = torch.tensor([[2.0, -0.5, 0.1], [-1.0, 0.4, 1.2]], dtype=torch.float64)
    output = CandidateELoss(
        label_smoothing=0.1,
        lambda_ent=0.3,
        lambda_margin=2.0,
        max_confidence_threshold=0.55,
    )(logits, torch.tensor([0, 2]))

    assert torch.equal(
        output["weighted_entropy_penalty"],
        output["entropy_penalty"] * 0.3,
    )
    assert torch.equal(
        output["weighted_margin_penalty"],
        output["margin_penalty"] * 2.0,
    )
    assert torch.equal(
        output["cal_penalty"],
        output["weighted_entropy_penalty"] + output["weighted_margin_penalty"],
    )
    assert torch.equal(output["total_loss"], output["ce_loss"] + output["cal_penalty"])


@pytest.mark.parametrize("num_classes", [2, 5])
def test_backward_gradients_are_finite(num_classes):
    torch.manual_seed(num_classes)
    logits = torch.randn(6, num_classes, dtype=torch.float64, requires_grad=True)
    targets = torch.arange(6) % num_classes

    output = CandidateELoss(
        label_smoothing=0.1,
        lambda_ent=0.2,
        lambda_margin=0.7,
        max_confidence_threshold=0.6,
    )(logits, targets)
    output["total_loss"].backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"label_smoothing": -0.1}, ValueError),
        ({"label_smoothing": 1.0}, ValueError),
        ({"lambda_ent": -0.1}, ValueError),
        ({"lambda_margin": -0.1}, ValueError),
        ({"max_confidence_threshold": 0.0}, ValueError),
        ({"max_confidence_threshold": 1.0}, ValueError),
        ({"lambda_ent": float("nan")}, ValueError),
        ({"lambda_margin": True}, TypeError),
    ],
)
def test_invalid_constructor_arguments_are_rejected(kwargs, error):
    with pytest.raises(error):
        CandidateELoss(**kwargs)


@pytest.mark.parametrize(
    ("logits", "targets", "error"),
    [
        (torch.randn(3), torch.tensor([0, 1, 0]), ValueError),
        (torch.randn(3, 1), torch.tensor([0, 0, 0]), ValueError),
        (torch.empty(0, 2), torch.empty(0, dtype=torch.long), ValueError),
        (torch.tensor([[0.0, float("nan")]]), torch.tensor([0]), ValueError),
        (torch.tensor([[0, 1], [1, 0]]), torch.tensor([0, 1]), TypeError),
        (torch.randn(2, 3), torch.tensor([[0], [1]]), ValueError),
        (torch.randn(2, 3), torch.tensor([0.0, 1.0]), TypeError),
        (torch.randn(2, 3), torch.tensor([0]), ValueError),
        (torch.randn(2, 3), torch.tensor([0, 3]), ValueError),
        (torch.randn(2, 3), torch.tensor([-1, 1]), ValueError),
    ],
)
def test_invalid_inputs_are_rejected(logits, targets, error):
    with pytest.raises(error):
        CandidateELoss()(logits, targets)


def test_stale_candidate_e_symbols_are_absent():
    source = inspect.getsource(sys.modules[CandidateELoss.__module__])
    for symbol in STALE_SYMBOLS:
        assert symbol not in source
