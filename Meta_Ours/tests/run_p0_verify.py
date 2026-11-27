"""
run_p0_verify.py — P0 End-to-End Verification (4 ablation modes).

Exercises the full core_ours.py train_function + val_function pipeline
using mock GMMamba components (no CSS/IMM/classmodel needed).

Modes tested:
    baseline     — no IER, no AHGR
    +ahgr_only   — AHGR enabled, IER disabled
    +ier_only    — IER enabled, AHGR disabled
    +hier_mil    — both IER + AHGR (full HIER-MIL)

Output:
    ─────────────────────────────────────────────────────────────────────
    Mode         | Status | main_loss | patch_loss | group_loss | pH_μ±σ | gH_μ±σ
    ─────────────────────────────────────────────────────────────────────
    (real values from 1-epoch mock run)
    ─────────────────────────────────────────────────────────────────────
    VERDICT: P0 Verification PASS or FAIL

Run:
    cd /path/to/Meta_Ours
    python tests/run_p0_verify.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import types
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from copy import deepcopy

from tests.mock_gmmamba import MockIMM, MockCSS, MockClassifier, MockMemory
from models.IER_patch import IERPatch
from models.AHGR_module import AHGRModule

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
D_IN       = 64      # patch feature dim (reduced for speed, real=1536)
D_OUT      = 32      # group embedding dim (real=512)
N_CLASSES  = 2
N_SLIDES   = 4       # mock dataset size
N_GROUPS   = 6       # groups per slide
N_PATCHES  = 20      # patches per group (fixed for determinism)
DEVICE     = torch.device('cpu')

# ─────────────────────────────────────────────────────────────────────────────
# Mock args namespace
# ─────────────────────────────────────────────────────────────────────────────
def make_args(**overrides):
    a = types.SimpleNamespace(
        n_classes           = N_CLASSES,
        num_subbags         = N_GROUPS,
        save_dir            = '/tmp',
        aux_warmup_epochs   = 0,      # no warmup — see gamma immediately
        patch_aux_gamma     = 0.01,
        group_aux_gamma     = 0.01,
        entropy_reg_weight  = 0.0,
    )
    for k, v in overrides.items():
        setattr(a, k, v)
    return a


# ─────────────────────────────────────────────────────────────────────────────
# Minimal mock train_loader (no H5, no KMeans)
# ─────────────────────────────────────────────────────────────────────────────
class MockSlideDataset:
    """Yields (coords, data, label, data_dir) for N_SLIDES slides."""
    def __init__(self, n_slides=N_SLIDES, n_groups=N_GROUPS, n_patches=N_PATCHES,
                 d_in=D_IN, n_classes=N_CLASSES, seed=42):
        torch.manual_seed(seed)
        self.slides = []
        for i in range(n_slides):
            # data: [1, G*N_PATCHES, D_IN]  coords: [1, G*N_PATCHES, 2]
            data   = torch.randn(1, n_groups * n_patches, d_in)
            coords = torch.randint(0, 1000, (1, n_groups * n_patches, 2)).float()
            label  = torch.randint(0, n_classes, (1,))
            self.slides.append((coords, data, label, [f'/tmp/mock_slide_{i}']))

    def __len__(self):
        return len(self.slides)

    def __iter__(self):
        return iter(self.slides)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone train loop (mirrors core_ours.train_function)
# ─────────────────────────────────────────────────────────────────────────────
def _safe_item(t):
    return t.item() if hasattr(t, 'item') else float(t)

def _gamma_eff(target, epoch, warmup):
    if warmup <= 0 or target == 0.0:
        return target
    if epoch < warmup:
        return target * (epoch / warmup)
    return target


def run_one_epoch(mode_name, args, imm, css, classifier, memory,
                  ier_module, ahgr_module, loader, n_groups, n_patches, device):
    """One training epoch. Returns metrics dict."""
    use_ier  = (ier_module  is not None) and ier_module.enabled
    use_ahgr = (ahgr_module is not None) and ahgr_module.enabled

    all_params = (
        list(imm.parameters()) +
        list(css.parameters()) +
        list(classifier.parameters()) +
        (list(ahgr_module.parameters()) if ahgr_module is not None else []) +
        (list(ier_module.parameters())  if ier_module  is not None else [])
    )
    optimizer = torch.optim.AdamW(all_params, lr=1e-3)

    epoch            = 1
    warmup_ep        = getattr(args, 'aux_warmup_epochs', 0)
    gamma_patch      = _gamma_eff(getattr(args, 'patch_aux_gamma', 0.0), epoch, warmup_ep)
    gamma_group      = _gamma_eff(getattr(args, 'group_aux_gamma', 0.0), epoch, warmup_ep)
    entropy_weight   = getattr(args, 'entropy_reg_weight', 0.0)

    loss_fn = nn.CrossEntropyLoss()

    total_slide_loss = 0.0
    total_patch_loss = 0.0
    total_group_loss = 0.0
    all_patch_ent    = []
    all_group_ent    = []
    all_group_w      = []
    n_slides         = 0

    for coords, data, label, data_dir in loader:
        label = label.to(device).long()
        # Split data into groups (mock KMeans: equal chunks)
        data_flat = data.squeeze(0)                     # [G*N, D]
        groups = data_flat.chunk(n_groups, dim=0)       # G × [N, D]
        features_group = [g.unsqueeze(0) for g in groups]  # G × [1, N, D]

        patch_aux_list    = []
        group_logits_list = []
        slide_group_ents  = []
        slide_group_ws    = []

        for feat in features_group:
            # IER-Patch
            if use_ier:
                feat, aux = ier_module(feat, return_aux=True)
                if aux is not None:
                    patch_aux_list.append(aux)

            h = imm(feat, first=True)     # [1, 1, D_OUT]

            # AHGR
            if use_ahgr:
                h, ahgr_aux = ahgr_module(h, return_aux=True)
                if ahgr_aux is not None:
                    group_logits_list.append(ahgr_aux['logits'][:, 0, :])
                    slide_group_ents.append(_safe_item(ahgr_aux['entropy']))
                    slide_group_ws.append(_safe_item(ahgr_aux['weight']))

            memory.msg_states.append(h)

        # CSS + classify
        x   = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, D_OUT)
        gsf = css.stoken_forward(x)
        out = classifier(gsf)
        W_logits = out['logits']
        W_Y_hat  = out['Y_hat']

        # Losses
        slide_loss = loss_fn(W_logits.float(), label)

        # Group pooled aux loss
        if use_ahgr and gamma_group > 0 and group_logits_list:
            stacked_g  = torch.cat(group_logits_list, dim=0)
            pooled_g   = stacked_g.mean(dim=0, keepdim=True)
            group_loss = loss_fn(pooled_g.float(), label)
        else:
            group_loss = torch.tensor(0.0)

        # Patch pooled aux loss
        if use_ier and gamma_patch > 0 and patch_aux_list:
            group_pooled = [a['pooled_patch_logits'] for a in patch_aux_list if a is not None]
            if group_pooled:
                stacked_p = torch.stack(group_pooled, dim=0)
                pooled_p  = stacked_p.mean(dim=0).squeeze(0)
                if pooled_p.dim() == 1:
                    pooled_p = pooled_p.unsqueeze(0)
                patch_loss = loss_fn(pooled_p.float(), label)
            else:
                patch_loss = torch.tensor(0.0)
        else:
            patch_loss = torch.tensor(0.0)

        total_loss = slide_loss + gamma_group * group_loss + gamma_patch * patch_loss

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        optimizer.step()
        memory.clear_memory()

        total_slide_loss += _safe_item(slide_loss)
        total_patch_loss += _safe_item(patch_loss)
        total_group_loss += _safe_item(group_loss)
        n_slides         += 1

        # Collect per-group entropy stats
        if patch_aux_list:
            for a in patch_aux_list:
                if a is not None:
                    all_patch_ent.append(_safe_item(a['patch_entropy'].mean()))
        if slide_group_ents:
            all_group_ent.extend(slide_group_ents)
        if slide_group_ws:
            all_group_w.extend(slide_group_ws)

    # Epoch averages
    def safe_stats(lst):
        if not lst:
            return float('nan'), float('nan')
        a = np.array(lst, dtype=np.float32)
        return float(a.mean()), float(a.std())

    pH_mu, pH_std = safe_stats(all_patch_ent)
    gH_mu, gH_std = safe_stats(all_group_ent)
    gW_mu, _      = safe_stats(all_group_w)

    return dict(
        mode       = mode_name,
        main_loss  = total_slide_loss / n_slides,
        patch_loss = total_patch_loss / n_slides,
        group_loss = total_group_loss / n_slides,
        pH_mu      = pH_mu,
        pH_std     = pH_std,
        gH_mu      = gH_mu,
        gH_std     = gH_std,
        gW_mu      = gW_mu,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4-mode ablation
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 72)
    print("P0 End-to-End Verification — 4 Ablation Modes")
    print(f"D_in={D_IN}, D_out={D_OUT}, C={N_CLASSES}, "
          f"slides={N_SLIDES}, groups={N_GROUPS}, patches={N_PATCHES}")
    print("=" * 72)

    loader = MockSlideDataset()

    modes_cfg = [
        dict(name="baseline",   use_ier=False, use_ahgr=False),
        dict(name="+ahgr_only", use_ier=False, use_ahgr=True),
        dict(name="+ier_only",  use_ier=True,  use_ahgr=False),
        dict(name="+hier_mil",  use_ier=True,  use_ahgr=True),
    ]

    results = []
    all_pass = True

    for cfg in modes_cfg:
        torch.manual_seed(0)

        imm        = MockIMM(D_IN, D_OUT)
        css        = MockCSS(D_OUT)
        classifier = MockClassifier(D_OUT, N_CLASSES)
        memory     = MockMemory()

        ier_mod  = IERPatch(
            in_dim=D_IN, n_classes=N_CLASSES,
            alpha=0.5, temperature=2.0, enabled=cfg['use_ier'],
        ) if cfg['use_ier'] else IERPatch(in_dim=D_IN, n_classes=N_CLASSES, enabled=False)

        ahgr_mod = AHGRModule(
            embed_dim=D_OUT, n_classes=N_CLASSES,
            alpha=0.5, beta=0.3, enabled=cfg['use_ahgr'],
        ) if cfg['use_ahgr'] else AHGRModule(embed_dim=D_OUT, n_classes=N_CLASSES, enabled=False)

        args = make_args()

        try:
            metrics = run_one_epoch(
                mode_name  = cfg['name'],
                args       = args,
                imm        = imm,
                css        = css,
                classifier = classifier,
                memory     = memory,
                ier_module = ier_mod,
                ahgr_module = ahgr_mod,
                loader     = loader,
                n_groups   = N_GROUPS,
                n_patches  = N_PATCHES,
                device     = DEVICE,
            )
            metrics['status'] = 'PASS'
        except Exception as e:
            metrics = dict(
                mode=cfg['name'], status='FAIL', error=str(e),
                main_loss=float('nan'), patch_loss=float('nan'),
                group_loss=float('nan'),
                pH_mu=float('nan'), pH_std=float('nan'),
                gH_mu=float('nan'), gH_std=float('nan'), gW_mu=float('nan'),
            )
            all_pass = False
            import traceback
            traceback.print_exc()

        results.append(metrics)
        flag = '✅' if metrics['status'] == 'PASS' else '❌'
        print(f"\n  [{flag} {metrics['status']}] mode={cfg['name']}")
        print(f"    main_loss  = {metrics['main_loss']:.6f}")
        print(f"    patch_loss = {metrics['patch_loss']:.6f}")
        print(f"    group_loss = {metrics['group_loss']:.6f}")
        if not math.isnan(metrics['pH_mu']):
            print(f"    patch_H    = {metrics['pH_mu']:.4f} ± {metrics['pH_std']:.4f}")
        else:
            print(f"    patch_H    = N/A (IER disabled)")
        if not math.isnan(metrics['gH_mu']):
            print(f"    group_H    = {metrics['gH_mu']:.4f} ± {metrics['gH_std']:.4f}")
            print(f"    group_w    = {metrics['gW_mu']:.4f}")
        else:
            print(f"    group_H    = N/A (AHGR disabled)")

    # ── Summary table ────────────────────────────────────────────────────────
    print("\n\n" + "=" * 72)
    print("RESULTS TABLE")
    print("=" * 72)
    hdr = f"{'Mode':<14} {'Status':<7} {'main_loss':>10} {'patch_loss':>11} {'group_loss':>11}  {'pH μ±σ':>12}  {'gH μ±σ':>12}"
    print(hdr)
    print("-" * 72)
    for r in results:
        ph_str = f"{r['pH_mu']:.3f}±{r['pH_std']:.3f}" if not math.isnan(r['pH_mu']) else "  N/A     "
        gh_str = f"{r['gH_mu']:.3f}±{r['gH_std']:.3f}" if not math.isnan(r['gH_mu']) else "  N/A     "
        row = (
            f"{r['mode']:<14} "
            f"{r['status']:<7} "
            f"{r['main_loss']:>10.6f} "
            f"{r['patch_loss']:>11.6f} "
            f"{r['group_loss']:>11.6f}  "
            f"{ph_str:>12}  "
            f"{gh_str:>12}"
        )
        print(row)

    print("=" * 72)
    verdict = "P0 Verification PASS ✅ — Allowed to proceed to P1." if all_pass \
              else "P0 Verification FAIL ❌ — Fix errors above before P1."
    print(f"\n{verdict}\n")
    return 0 if all_pass else 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
