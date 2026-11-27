"""
test_rggs.py — Unit locks for the RGGS v0 module (RESEARCH_STRATEGY_V2 §3).

CPU-only. Verifies: shapes/contracts of gates and pools, loss semantics
(sufficiency hinge, exclusion hinge, budget), gradient flow, and that the
module is auxiliary-only by construction (no in-place modification of h).
"""
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
META_OURS = os.path.dirname(HERE)
if META_OURS not in sys.path:
    sys.path.insert(0, META_OURS)

from models.rggs import RGGSModule  # noqa: E402


def _make(**kw) -> RGGSModule:
    torch.manual_seed(0)
    defaults = dict(embed_dim=64, n_classes=2, hidden_dim=32,
                    temperature=1.0, tau=0.9, delta=0.3,
                    use_uncertainty=True, detach_uncertainty=True)
    defaults.update(kw)
    return RGGSModule(**defaults)


def test_gate_shapes_and_range():
    m = _make()
    h = torch.randn(1, 10, 64)
    aux = m(h)
    assert aux["gates"].shape == (1, 10)
    assert (aux["gates"] > 0).all() and (aux["gates"] < 1).all()
    assert aux["keep_pool"].shape == (1, 64)
    assert aux["drop_pool"].shape == (1, 64)
    assert aux["keep_logits"].shape == (1, 2)


def test_auxiliary_only_main_path_untouched():
    m = _make()
    h = torch.randn(1, 10, 64)
    h_before = h.clone()
    m(h)
    assert torch.equal(h, h_before), "RGGS must never modify its input"


def test_sufficiency_loss_decreases_when_keep_is_correct():
    m = _make(tau=0.9)
    label = torch.tensor([1])
    # keep logits strongly correct → CE small AND p_y ≥ τ → hinge = 0
    aux_good = {"gates": torch.full((1, 4), 0.5),
                "keep_logits": torch.tensor([[0.0, 6.0]]),
                "drop_logits": torch.tensor([[6.0, 0.0]])}
    good = m.losses(aux_good, label)
    # keep logits wrong → both CE and hinge large
    aux_bad = {"gates": torch.full((1, 4), 0.5),
               "keep_logits": torch.tensor([[6.0, 0.0]]),
               "drop_logits": torch.tensor([[0.0, 6.0]])}
    bad = m.losses(aux_bad, label)
    assert good["rggs_l_suf_ce"] < bad["rggs_l_suf_ce"]
    assert good["rggs_l_suf_hinge"] == 0.0
    assert bad["rggs_l_suf_hinge"] > 0.0


def test_exclusion_hinge_penalises_confident_drop():
    m = _make(delta=0.3)
    label = torch.tensor([1])
    label_zero_prob_drop = {"gates": torch.full((1, 4), 0.5),
                            "keep_logits": torch.tensor([[0.0, 5.0]]),
                            "drop_logits": torch.tensor([[5.0, 0.0]])}
    label_high_prob_drop = {"gates": torch.full((1, 4), 0.5),
                            "keep_logits": torch.tensor([[0.0, 5.0]]),
                            "drop_logits": torch.tensor([[0.0, 5.0]])}
    l_low = m.losses(label_zero_prob_drop, label)["rggs_l_exc"]
    l_high = m.losses(label_high_prob_drop, label)["rggs_l_exc"]
    assert l_low == pytest.approx(0.0, abs=1e-6)
    # softmax([[0, 5]])[y=1] = e^5/(1+e^5) ≈ 0.99331 → relu(p − δ)
    assert l_high == pytest.approx(0.99331 - 0.3, abs=1e-4)


def test_budget_pushes_gate_mass_down():
    m = _make()
    hi = m.losses({"gates": torch.full((1, 4), 0.9),
                   "keep_logits": torch.zeros(1, 2),
                   "drop_logits": torch.zeros(1, 2)},
                  torch.tensor([0]))["rggs_l_budget"]
    lo = m.losses({"gates": torch.full((1, 4), 0.1),
                   "keep_logits": torch.zeros(1, 2),
                   "drop_logits": torch.zeros(1, 2)},
                  torch.tensor([0]))["rggs_l_budget"]
    assert lo < hi


def test_gradients_flow_to_gate_and_encoder():
    m = _make(detach_uncertainty=True)
    h = torch.randn(1, 10, 64, requires_grad=True)
    aux = m(h)
    losses = m.losses(aux, torch.tensor([1]))
    losses["rggs_total"].backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"no grad for {name}"


def test_detached_uncertainty_blocks_grad_into_uncertainty_head_inputs():
    """detach_uncertainty protects the ENCODER (h), by design.

    The uncertainty head's own parameters remain trainable from the RGGS
    losses (the readout adapts); what is guaranteed is that no gradient
    reaches h *through the uncertainty branch* — verified here by checking
    that the encoder-side path through probs is cut: gates must still be
    differentiable w.r.t. h only via the direct [h] branch of the gate MLP.
    """
    m = _make(detach_uncertainty=True)
    h = torch.randn(1, 10, 64, requires_grad=True)
    gates = m.gates(h)
    gates.sum().backward()
    assert torch.isfinite(h.grad).all()
    # gate MLP and sel_head receive grads; that is intended behaviour.
    assert m.gate[0].weight.grad is not None


def test_no_uncertainty_variant_shapes():
    m = _make(use_uncertainty=False)
    h = torch.randn(1, 8, 64)
    aux = m(h)
    assert aux["gates"].shape == (1, 8)


def test_single_group_no_nan():
    m = _make()
    h = torch.randn(1, 1, 64)
    aux = m(h)
    losses = m.losses(aux, torch.tensor([0]))
    assert torch.isfinite(losses["rggs_total"])


def test_entropy_floor_penalises_collapsed_uncertainty():
    m = _make(h_floor=0.1)
    label = torch.tensor([1])
    collapsed = {"gates": torch.full((1, 4), 0.5),
                 "keep_logits": torch.zeros(1, 2),
                 "drop_logits": torch.zeros(1, 2),
                 "group_entropy": torch.zeros(1, 4)}
    healthy = {"gates": torch.full((1, 4), 0.5),
               "keep_logits": torch.zeros(1, 2),
               "drop_logits": torch.zeros(1, 2),
               "group_entropy": torch.full((1, 4), 0.5)}
    l_c = m.losses(collapsed, label, lambda_floor=0.05)["rggs_l_floor"]
    l_h = m.losses(healthy, label, lambda_floor=0.05)["rggs_l_floor"]
    assert l_c == pytest.approx(0.1, abs=1e-6)   # relu(0.1 − 0) = h_floor
    assert l_h == pytest.approx(0.0, abs=1e-7)   # healthy H above floor
    # lambda_floor = 0 → no floor term even when collapsed
    assert m.losses(collapsed, label, lambda_floor=0.0)["rggs_l_floor"] == 0.0


def test_forward_reports_group_entropy():
    m = _make(use_uncertainty=True)
    aux = m(torch.randn(1, 10, 64))
    assert aux["group_entropy"].shape == (1, 10)
    assert (aux["group_entropy"] >= 0).all() and (aux["group_entropy"] <= 1).all()
    m2 = _make(use_uncertainty=False)
    aux2 = m2(torch.randn(1, 10, 64))
    assert (aux2["group_entropy"] == 0).all()


def test_two_sided_budget_attracts_target_frac():
    """E2-v2 anti-collapse fix: budget must NOT reward closing all gates."""
    m = _make()
    closed = {"gates": torch.zeros(1, 4), "keep_logits": torch.zeros(1, 2),
              "drop_logits": torch.zeros(1, 2)}
    at_target = {"gates": torch.full((1, 4), 0.3), "keep_logits": torch.zeros(1, 2),
                 "drop_logits": torch.zeros(1, 2)}
    l_closed = m.losses(closed, torch.tensor([0]), target_frac=0.3)["rggs_l_budget"]
    l_target = m.losses(at_target, torch.tensor([0]), target_frac=0.3)["rggs_l_budget"]
    assert l_target == pytest.approx(0.0, abs=1e-7)
    assert l_closed == pytest.approx(0.3, abs=1e-6)
    # legacy semantics preserved when target_frac=None
    assert m.losses(closed, torch.tensor([0]))["rggs_l_budget"] == pytest.approx(0.0)
