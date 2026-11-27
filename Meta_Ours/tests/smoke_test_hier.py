"""
smoke_test_hier.py — P0.6 unit / smoke tests for HIER-MIL modules.

Tests:
    1. MultiClassEntropyHead  — shape, range, no NaN
    2. EntropyRouting         — shape, W.sum≈1, backward
    3. IERPatch               — C=2/3/4, pooled logits shape, CE backward
    4. AHGRModule             — shape, return_aux, pooled group loss
    5. Integration            — mock group loop (IER → dummy IMM → AHGR)

Run:
    cd /path/to/Meta_Ours
    python -m pytest tests/smoke_test_hier.py -v
    # or directly:
    python tests/smoke_test_hier.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.entropy_routing import MultiClassEntropyHead, EntropyRouting
from models.IER_patch import IERPatch
from models.AHGR_module import AHGRModule
from models.grace import GraceLOOJSHead, apply_grace_embedding_routing

PASS  = "✅ PASS"
FAIL  = "❌ FAIL"


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — MultiClassEntropyHead
# ─────────────────────────────────────────────────────────────────────────────
def test_multiclass_entropy_head():
    print("\n── Test 1: MultiClassEntropyHead ──")
    results = []

    for C in (2, 3, 4):
        head = MultiClassEntropyHead(in_dim=1536, n_classes=C, temperature=2.0)

        # ── 3D input ────────────────────────────────────────────────
        B, N, D = 2, 100, 1536
        x = torch.randn(B, N, D)
        logits, probs, entropy = head(x)

        ok_shape   = (logits.shape == (B, N, C)
                      and probs.shape == (B, N, C)
                      and entropy.shape == (B, N, 1))
        ok_range   = (entropy.min().item() >= -1e-5
                      and entropy.max().item() <= 1.0 + 1e-5)
        ok_nan     = not (torch.isnan(logits).any()
                         or torch.isnan(probs).any()
                         or torch.isnan(entropy).any())
        ok_sum     = torch.allclose(probs.sum(-1),
                                    torch.ones(B, N), atol=1e-4)

        # ── 2D input (auto-batch) ────────────────────────────────────
        x2 = torch.randn(N, D)
        l2, p2, e2 = head(x2)
        ok_2d = (l2.shape == (N, C) and p2.shape == (N, C) and e2.shape == (N, 1))

        status = PASS if all([ok_shape, ok_range, ok_nan, ok_sum, ok_2d]) else FAIL
        print(f"  C={C}: shape={ok_shape} range={ok_range} "
              f"noNaN={ok_nan} sum1={ok_sum} 2D={ok_2d} → {status}")
        results.append(status == PASS)

    return all(results)


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — EntropyRouting
# ─────────────────────────────────────────────────────────────────────────────
def test_entropy_routing():
    print("\n── Test 2: EntropyRouting ──")
    results = []

    for mode in ("linear", "parabola"):
        router = EntropyRouting(alpha=0.5, entropy_mode=mode, w_min=0.5, w_max=2.0)

        B, N, D = 1, 80, 512
        x       = torch.randn(B, N, D, requires_grad=True)
        entropy = torch.rand(B, N, 1)           # ∈ [0, 1]
        attn    = torch.randn(B, N, 1)

        x_rw, W, scale = router(x, entropy, attn)

        ok_shape   = (x_rw.shape == (B, N, D) and W.shape == (B, N, 1)
                      and scale.shape == (B, N, 1))
        ok_W_sum   = torch.allclose(W.sum(dim=1).squeeze(-1),
                                    torch.ones(B), atol=1e-4)
        ok_scale   = (scale.min().item() >= 0.5 - 1e-5
                      and scale.max().item() <= 2.0 + 1e-5)
        ok_nan     = not torch.isnan(x_rw).any()

        # no-attn branch
        x_rw2, W2, _ = router(x, entropy, attn_logits=None)
        ok_noattn  = (x_rw2.shape == (B, N, D))

        # backward
        try:
            x_rw.mean().backward()
            ok_grad = x.grad is not None and not torch.isnan(x.grad).any()
        except Exception as e:
            ok_grad = False
            print(f"  backward error: {e}")

        status = PASS if all([ok_shape, ok_W_sum, ok_scale, ok_nan, ok_noattn, ok_grad]) else FAIL
        print(f"  mode={mode}: shape={ok_shape} W_sum1={ok_W_sum} "
              f"scale_clamp={ok_scale} noNaN={ok_nan} grad={ok_grad} → {status}")
        results.append(status == PASS)

    return all(results)


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — IERPatch
# ─────────────────────────────────────────────────────────────────────────────
def test_ier_patch():
    print("\n── Test 3: IERPatch ──")
    results = []

    for C in (2, 3, 4):
        ier = IERPatch(in_dim=1536, n_classes=C, alpha=0.5, temperature=2.0)

        # group with 60 patches (typical KMeans group size)
        B, N, D = 1, 60, 1536
        x       = torch.randn(B, N, D)
        label   = torch.randint(0, C, (B,))

        x_rw, aux = ier(x, return_aux=True)

        ok_shape_xrw = (x_rw.shape == (B, N, D))
        ok_aux       = (aux is not None
                        and aux['patch_logits'].shape   == (B, N, C)
                        and aux['patch_entropy'].shape  == (B, N, 1)
                        and aux['patch_weights'].shape  == (B, N, 1)
                        and aux['pooled_patch_logits'].shape == (B, C))
        ok_ent_range = (aux['patch_entropy'].min().item() >= -1e-5
                        and aux['patch_entropy'].max().item() <= 1.0 + 1e-5)
        ok_W_sum     = torch.allclose(
            aux['patch_weights'].sum(dim=1).squeeze(-1),
            torch.ones(B), atol=1e-4
        )
        ok_nan       = not (torch.isnan(x_rw).any()
                            or torch.isnan(aux['pooled_patch_logits']).any())

        # CE loss + backward
        try:
            loss = F.cross_entropy(aux['pooled_patch_logits'], label)
            loss.backward()
            ok_grad = True
        except Exception as e:
            ok_grad = False
            print(f"  C={C} backward error: {e}")

        # pass-through when disabled
        ier_off     = IERPatch(in_dim=1536, n_classes=C, enabled=False)
        x_pt, aux_pt = ier_off(x, return_aux=True)
        ok_passthrough = (torch.equal(x_pt, x) and aux_pt is None)

        # 2D input
        x2 = torch.randn(N, D)
        out2 = ier(x2, return_aux=False)
        ok_2d = (out2.shape == (N, D))

        status = PASS if all([ok_shape_xrw, ok_aux, ok_ent_range,
                               ok_W_sum, ok_nan, ok_grad, ok_passthrough, ok_2d]) else FAIL
        print(f"  C={C}: shape={ok_shape_xrw} aux={ok_aux} range={ok_ent_range} "
              f"Wsum1={ok_W_sum} noNaN={ok_nan} grad={ok_grad} "
              f"passthru={ok_passthrough} 2D={ok_2d} → {status}")
        results.append(status == PASS)

    return all(results)


# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — AHGRModule
# ─────────────────────────────────────────────────────────────────────────────
def test_ahgr_module():
    print("\n── Test 4: AHGRModule ──")
    results = []

    for C in (2, 3, 4):
        ahgr = AHGRModule(embed_dim=512, n_classes=C, alpha=0.5, beta=0.3,
                          w_min=0.5, w_max=2.0, temperature=1.0)

        # GMMamba pipeline: stacked group embeddings
        h      = torch.randn(1, 1, 512)
        label  = torch.randint(0, C, (1,))

        # ── return_aux ─────────────────────────────────────────────
        h_prime, aux = ahgr(h, return_aux=True)

        ok_shape  = (h_prime.shape == (1, 1, 512))
        ok_aux    = (aux is not None
                     and aux['logits'].shape == (1, 1, C)
                     and aux['probs'].shape  == (1, 1, C))
        ok_w      = (aux['weight'].shape == (1, 1))
        ok_ent    = (0.0 - 1e-5 <= aux['entropy'].mean().item() <= 1.0 + 1e-5)
        ok_nan    = not torch.isnan(h_prime).any()

        # ── return_logits (backward compat) ────────────────────────
        h_prime2, z = ahgr(h, return_logits=True)
        ok_compat = (z.shape == (1, 1, C) and h_prime2.shape == (1, 1, 512))

        # ── pooled group loss (stacked groups) ─────────────
        G = 10  # simulate 10 groups
        h_all = torch.randn(1, G, 512)
        _, aux_all = ahgr(h_all, return_aux=True)
        group_logits_list = []
        for i in range(G):
            group_logits_list.append(aux_all['logits'][:, i, :])   # [1, C]

        stacked  = torch.cat(group_logits_list, dim=0)  # [G, C]
        pooled_g = stacked.mean(dim=0, keepdim=True)    # [1, C]
        ok_pool  = (pooled_g.shape == (1, C))

        try:
            loss = F.cross_entropy(pooled_g, label)
            loss.backward()
            ok_loss_grad = True
        except Exception as e:
            ok_loss_grad = False
            print(f"  C={C} group loss backward error: {e}")

        # ── pass-through when disabled ──────────────────────────────
        ahgr_off = AHGRModule(embed_dim=512, n_classes=C, enabled=False)
        h_pt     = ahgr_off(h)
        ok_pt    = torch.equal(h_pt, h)

        status = PASS if all([ok_shape, ok_aux, ok_w, ok_ent, ok_nan,
                               ok_compat, ok_pool, ok_loss_grad, ok_pt]) else FAIL
        print(f"  C={C}: shape={ok_shape} aux={ok_aux} w_clamp={ok_w} "
              f"ent_range={ok_ent} noNaN={ok_nan} compat={ok_compat} "
              f"pool={ok_pool} loss_grad={ok_loss_grad} passthru={ok_pt} → {status}")
        results.append(status == PASS)

    return all(results)


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — Integration: mock group loop (IER → dummy IMM → AHGR)
# ─────────────────────────────────────────────────────────────────────────────
def test_integration_group_loop():
    """Simulate core_ours.py train loop (no real IMM/CSS needed)."""
    print("\n── Test 5: Integration (mock group loop) ──")

    C      = 2
    G      = 10      # num groups
    D_in   = 1536    # UNI2-h
    D_out  = 512     # IMM output dim
    label  = torch.randint(0, C, (1,))

    ier  = IERPatch(in_dim=D_in,  n_classes=C, alpha=0.5, enabled=True)
    ahgr = AHGRModule(embed_dim=D_out, n_classes=C, alpha=0.5, enabled=True)

    # Dummy IMM (linear projection, not real Mamba)
    dummy_imm = nn.Sequential(
        nn.Linear(D_in, D_out),
        nn.ReLU(),
    )

    patch_aux_list    = []
    group_logits_list = []
    group_embeddings  = []

    for g in range(G):
        n_g  = torch.randint(30, 120, (1,)).item()  # variable group size
        feat = torch.randn(1, n_g, D_in)

        # IER-Patch BEFORE IMM
        feat, aux = ier(feat, return_aux=True)
        patch_aux_list.append(aux)

        # Mock IMM: aggregate patch features → [1, 1, D_out]
        h = dummy_imm(feat).mean(dim=1, keepdim=True)   # [1, 1, D_out]
        group_embeddings.append(h)

    # Stack group embeddings: [1, G, D_out]
    h_all = torch.cat(group_embeddings, dim=1)

    # AHGR globally
    h_all, ahgr_aux = ahgr(h_all, return_aux=True)
    for i in range(h_all.shape[1]):
        group_logits_list.append(ahgr_aux['logits'][:, i, :])   # [1, C]

    # ── pooled patch aux loss ─────────────────────────────────────────
    group_pooled = [a['pooled_patch_logits'] for a in patch_aux_list if a is not None]
    stacked_p    = torch.stack(group_pooled, dim=0)          # [G, 1, C]
    pooled_p     = stacked_p.mean(dim=0).squeeze(0)          # [C]
    if pooled_p.dim() == 1:
        pooled_p = pooled_p.unsqueeze(0)                     # [1, C]

    # ── pooled group aux loss ─────────────────────────────────────────
    stacked_g    = torch.cat(group_logits_list, dim=0)       # [G, C]
    pooled_g     = stacked_g.mean(dim=0, keepdim=True)       # [1, C]

    # ── total loss simulation ─────────────────────────────────────────
    dummy_slide_logits = torch.randn(1, C)
    L_slide  = F.cross_entropy(dummy_slide_logits, label)
    L_patch  = F.cross_entropy(pooled_p, label)
    L_group  = F.cross_entropy(pooled_g, label)
    L_total  = L_slide + 0.01 * L_patch + 0.01 * L_group

    try:
        L_total.backward()
        ok_backward = True
    except Exception as e:
        ok_backward = False
        print(f"  backward error: {e}")

    ok_shapes = (pooled_p.shape == (1, C) and pooled_g.shape == (1, C))
    ok_nan    = not (torch.isnan(L_patch) or torch.isnan(L_group))
    ok_len    = (len(patch_aux_list) == G and len(group_logits_list) == G)

    status = PASS if all([ok_backward, ok_shapes, ok_nan, ok_len]) else FAIL
    print(f"  backward={ok_backward} shapes={ok_shapes} "
          f"noNaN={ok_nan} G_len={ok_len} → {status}")
    return status == PASS


# ─────────────────────────────────────────────────────────────────────────────
# Test 6 — GRACE Phase A LOO-JS loss
# ─────────────────────────────────────────────────────────────────────────────
def test_grace_phase_a():
    print("\n── Test 6: GRACE Phase A LOO-JS ──")
    results = []

    for C in (2, 3, 4):
        grace = GraceLOOJSHead(embed_dim=512, n_classes=C, tau=1.0, alpha_floor=0.1)
        h = torch.randn(1, 8, 512)
        label = torch.randint(0, C, (1,))
        out = grace(h, label)

        ok_shapes = (out['group_logits'].shape == (8, C)
                     and out['group_probs'].shape == (8, C)
                     and out['group_unc'].shape == (8,)
                     and out['group_alpha'].shape == (8,))
        ok_finite = (torch.isfinite(out['loss_base'])
                     and torch.isfinite(out['loss_unc'])
                     and torch.isfinite(out['target']).all()
                     and torch.isfinite(out['group_alpha']).all())
        ok_alpha = torch.allclose(out['group_alpha'].sum(), torch.tensor(1.0), atol=1e-5)
        ok_floor = out['group_alpha'].min().item() >= (0.1 / 8) - 1e-6

        try:
            loss = 0.1 * out['loss_base'] + 0.05 * out['loss_unc']
            loss.backward()
            ok_grad = True
        except Exception as e:
            ok_grad = False
            print(f"  C={C} backward error: {e}")

        routed_zero, diag_zero = apply_grace_embedding_routing(h, out['group_alpha'], beta=0.0)
        uniform_alpha = torch.full_like(out['group_alpha'], 1.0 / out['group_alpha'].numel())
        routed_uniform, diag_uniform = apply_grace_embedding_routing(h, uniform_alpha, beta=1.0)
        routed_learned, diag_learned = apply_grace_embedding_routing(h, out['group_alpha'], beta=1.0)
        ok_route = (torch.allclose(routed_zero, h, atol=1e-7)
                    and torch.allclose(routed_uniform, h, atol=1e-6)
                    and torch.isfinite(routed_learned).all()
                    and torch.allclose(diag_learned['routing_scale_mean'], torch.tensor(1.0), atol=1e-5)
                    and torch.isfinite(diag_zero['routing_scale_std'])
                    and torch.isfinite(diag_uniform['routing_scale_std']))

        status = PASS if all([ok_shapes, ok_finite, ok_alpha, ok_floor, ok_grad, ok_route]) else FAIL
        print(f"  C={C}: shapes={ok_shapes} finite={ok_finite} "
              f"alpha_sum={ok_alpha} floor={ok_floor} grad={ok_grad} route={ok_route} → {status}")
        results.append(status == PASS)

    single = GraceLOOJSHead(embed_dim=512, n_classes=2)
    out_single = single(torch.randn(1, 1, 512), torch.tensor([1]))
    ok_single = (out_single['loss_unc'].item() == 0.0
                 and out_single['single_group_skip_count'] == 1)
    print(f"  single_group_skip={ok_single} → {PASS if ok_single else FAIL}")
    results.append(ok_single)
    return all(results)


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("HIER-MIL P0 Smoke Tests")
    print("=" * 60)

    results = {
        "1_MultiClassEntropyHead": test_multiclass_entropy_head(),
        "2_EntropyRouting":        test_entropy_routing(),
        "3_IERPatch":              test_ier_patch(),
        "4_AHGRModule":            test_ahgr_module(),
        "5_Integration":           test_integration_group_loop(),
        "6_GRACEPhaseA":           test_grace_phase_a(),
    }

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_pass = True
    for name, ok in results.items():
        status = PASS if ok else FAIL
        print(f"  {name:40s} {status}")
        if not ok:
            all_pass = False

    print()
    if all_pass:
        print("All tests PASSED ✅")
        sys.exit(0)
    else:
        print("Some tests FAILED ❌  — see output above.")
        sys.exit(1)
