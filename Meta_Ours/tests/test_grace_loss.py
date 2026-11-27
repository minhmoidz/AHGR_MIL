import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.grace import GraceLOOJSHead, apply_grace_embedding_routing


def test_grace_shapes_finite_and_alpha_floor():
    for C in (2, 3, 4):
        torch.manual_seed(C)
        head = GraceLOOJSHead(embed_dim=512, n_classes=C, tau=1.0, alpha_floor=0.1)
        h = torch.randn(1, 6, 512)
        label = torch.randint(0, C, (1,))

        out = head(h, label)

        assert out["group_logits"].shape == (6, C)
        assert out["group_probs"].shape == (6, C)
        assert out["group_unc"].shape == (6,)
        assert out["group_alpha"].shape == (6,)
        assert torch.isfinite(out["loss_base"])
        assert torch.isfinite(out["loss_unc"])
        assert torch.isfinite(out["target"]).all()
        assert torch.isfinite(out["group_unc"]).all()
        assert torch.allclose(out["group_probs"].sum(-1), torch.ones(6), atol=1e-5)
        assert torch.allclose(out["group_alpha"].sum(), torch.tensor(1.0), atol=1e-5)
        assert out["group_alpha"].min().item() >= (0.1 / 6) - 1e-6
        assert out["nan_count"].item() == 0


def test_grace_loo_teacher_excludes_current_group():
    head = GraceLOOJSHead(embed_dim=4, n_classes=3, eps=1e-8)
    probs = torch.tensor([
        [0.80, 0.10, 0.10],
        [0.20, 0.70, 0.10],
        [0.10, 0.20, 0.70],
        [0.45, 0.45, 0.10],
    ])

    target = head._loo_js_target(probs)
    expected = []
    for k in range(probs.shape[0]):
        others = torch.cat([probs[:k], probs[k + 1:]], dim=0)
        teacher = others.mean(dim=0)
        mixture = 0.5 * (probs[k] + teacher)
        kl_group = (probs[k] * (probs[k].log() - mixture.log())).sum()
        kl_teacher = (teacher * (teacher.log() - mixture.log())).sum()
        expected.append(0.5 * (kl_group + kl_teacher))
    expected = torch.stack(expected)

    assert torch.allclose(target, expected, atol=1e-6)
    all_group_teacher = probs.mean(dim=0)
    all_group_mixture = 0.5 * (probs[0] + all_group_teacher)
    all_group_js = 0.5 * (
        (probs[0] * (probs[0].log() - all_group_mixture.log())).sum()
        + (all_group_teacher * (all_group_teacher.log() - all_group_mixture.log())).sum()
    )
    assert not torch.allclose(expected[0], all_group_js, atol=1e-6)


def test_grace_identical_group_probs_have_near_zero_js():
    head = GraceLOOJSHead(embed_dim=4, n_classes=3)
    probs = torch.tensor([
        [0.2, 0.3, 0.5],
        [0.2, 0.3, 0.5],
        [0.2, 0.3, 0.5],
    ])

    target = head._loo_js_target(probs)

    assert torch.allclose(target, torch.zeros_like(target), atol=1e-7)


def test_grace_single_group_skips_uncertainty_loss():
    head = GraceLOOJSHead(embed_dim=512, n_classes=2)
    h = torch.randn(1, 1, 512)
    label = torch.tensor([1])

    out = head(h, label)

    assert torch.isfinite(out["loss_base"])
    assert out["loss_unc"].item() == 0.0
    assert out["single_group_skip_count"] == 1
    assert out["target_flat_count"] == 1
    assert out["nan_count"].item() == 0


def test_grace_flat_target_skips_uncertainty_loss():
    head = GraceLOOJSHead(embed_dim=512, n_classes=2)
    with torch.no_grad():
        head.group_head.weight.zero_()
        head.group_head.bias.zero_()
    h = torch.randn(1, 5, 512)
    label = torch.tensor([0])

    out = head(h, label)

    assert torch.allclose(out["target"], torch.zeros_like(out["target"]), atol=1e-6)
    assert out["loss_unc"].item() == 0.0
    assert out["target_flat_count"] == 1
    assert out["nan_count"].item() == 0


def test_grace_backward_has_finite_gradients():
    torch.manual_seed(7)
    head = GraceLOOJSHead(embed_dim=512, n_classes=3)
    h = torch.randn(1, 8, 512)
    label = torch.tensor([2])

    out = head(h, label)
    loss = 0.1 * out["loss_base"] + 0.05 * out["loss_unc"]
    loss.backward()

    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


def test_grace_controls_keep_alpha_valid():
    head = GraceLOOJSHead(embed_dim=512, n_classes=2, alpha_floor=0.2)
    h = torch.randn(1, 4, 512)
    label = torch.tensor([1])

    for control in ("none", "random_reliability", "reversed_reliability", "uniform", "no_unc_loss"):
        out = head(h, label, control=control)
        alpha = out["group_alpha"]
        assert torch.isfinite(alpha).all()
        assert torch.allclose(alpha.sum(), torch.tensor(1.0), atol=1e-5)
        assert alpha.min().item() >= (0.2 / 4) - 1e-6

    out = head(h, label, control="uniform")
    assert torch.allclose(out["group_alpha"], torch.full((4,), 0.25), atol=1e-6)

    out = head(h, label, control="no_unc_loss")
    assert out["loss_unc"].item() == 0.0


def test_grace_embedding_routing_beta_zero_identity():
    h = torch.randn(1, 5, 512)
    alpha = torch.tensor([0.05, 0.10, 0.15, 0.30, 0.40])

    routed, diag = apply_grace_embedding_routing(h, alpha, beta=0.0)

    assert torch.allclose(routed, h, atol=1e-7)
    assert torch.isfinite(diag["routing_scale_mean"])
    assert torch.allclose(diag["routing_scale_mean"], torch.tensor(1.0), atol=1e-6)


def test_grace_embedding_routing_uniform_identity():
    h = torch.randn(1, 6, 512)
    alpha = torch.full((6,), 1.0 / 6.0)

    for beta in (0.0, 0.5, 1.0):
        routed, diag = apply_grace_embedding_routing(h, alpha, beta=beta)
        assert torch.allclose(routed, h, atol=1e-6)
        assert torch.allclose(diag["routing_scale_mean"], torch.tensor(1.0), atol=1e-6)
        assert torch.allclose(diag["routing_scale_std"], torch.tensor(0.0), atol=1e-6)


def test_grace_embedding_routing_scale_mean_one():
    h = torch.randn(1, 4, 8)
    alpha = torch.tensor([0.10, 0.20, 0.30, 0.40])

    routed, diag = apply_grace_embedding_routing(h, alpha, beta=1.0)

    assert routed.shape == h.shape
    assert torch.isfinite(routed).all()
    assert torch.allclose(diag["routing_scale_mean"], torch.tensor(1.0), atol=1e-6)
    assert diag["routing_scale_min"].item() >= 0.0


def test_grace_reversed_control_changes_alpha_direction():
    head = GraceLOOJSHead(embed_dim=512, n_classes=2, alpha_floor=0.0)
    unc = torch.tensor([0.1, 0.2, 0.7, 1.5])

    alpha_learned = head._alpha_from_uncertainty(unc, control="none")
    alpha_reversed = head._alpha_from_uncertainty(unc, control="reversed_reliability")

    assert alpha_learned.argmax().item() == unc.argmin().item()
    assert alpha_reversed.argmax().item() == unc.argmax().item()
