"""
CSS Selection Analysis.

Loads Ours-GMMamba checkpoints (TCGA-ESCA, 5 folds) and measures which
group CSS would select at two points in the pipeline:

  before_ahgr: CSS applied to raw CGA outputs {h_g'}, no reweighting
  after_ahgr:  CSS applied to AHGR-reweighted outputs {w_g * h_g'}

For each selected group, records its normalized entropy H̃_g and whether
it is a hard group (H̃_g > 0.5) or easy group.

This directly tests the CSS norm-bias hypothesis:
  - Before AHGR: expect CSS to select easy groups (low H̃_g)
  - After AHGR:  expect CSS to select hard groups  (high H̃_g)

Output: experiments/css_selection_stats.json and a printed table.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
import h5py
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GMMAMBA_DIR = os.path.join(ROOT, 'GMMamba', 'GMMamba')
OURS_DIR    = os.path.join(ROOT, 'Ours-GMMamba')
MAMBAMIL_DIR = os.path.join(ROOT, 'MambaMIL', 'MambaMIL')
for p in [OURS_DIR, GMMAMBA_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)
if MAMBAMIL_DIR not in sys.path:
    sys.path.append(MAMBAMIL_DIR)

from utils.createmode import create_model
from ours_models.AHGR_module import AHGRModule
from ours_models.cross_group_attention import CrossGroupAttentionWithCLS
from datasets.pre_input_data import grouping


class ArgsWrapper:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


CKPT_BASE   = os.path.join(ROOT, 'results', 'Ours-GMMamba', 'TCGA-ESCA')
FEAT_DIR    = os.path.join(ROOT, 'data', 'TCGA-ESCA', 'TCGA-ESCA', 'features')
SPLIT_BASE  = os.path.join(ROOT, 'splits', 'TCGA-ESCA')
OUT_JSON    = os.path.join(ROOT, 'experiments', 'css_selection_stats.json')
VERSION     = 'v_temp2_cga_ls_cls'
N_FOLDS     = 5
EMBED_DIM   = 512
N_CLASSES   = 2
NUM_SUBBAGS = 10


def load_models(fold, device):
    ckpt_dir  = os.path.join(CKPT_BASE, f'fold_{fold}', VERSION)
    ckpt_path = os.path.join(ckpt_dir, 'best_model.pth')
    if not os.path.exists(ckpt_path):
        print(f"  [skip] fold {fold}: no checkpoint at {ckpt_path}")
        return None

    inner = ArgsWrapper(
        in_chans=1536, embed_dim=EMBED_DIM, num_subbags=NUM_SUBBAGS,
        mask_ratio=0.3, n_classes=N_CLASSES, num_layers=1, mambamil_layer=1,
        mambamil_type='BiMamba', drop_out=0.25, epoch=100, seed=42,
        save_dir=ckpt_dir, attn='normal', h5=FEAT_DIR,
        csv=os.path.join(ckpt_dir, 'gmmamba_split.csv'),
        flod=str(fold), arch='TCGA-ESCA', cls=True, num_msg=1, ape=True,
        group_entropy_weight=0.01, entropy_reg_weight=0.05,
        use_contrastive_reweight=False, use_cross_group_attn=True,
        reweight_alpha=0.5, reweight_beta=0.3, reweight_min=0.5, reweight_max=2.0,
    )

    basedmodel, classifymodel, memory, super_token_model = create_model(inner)
    ahgr = AHGRModule(embed_dim=EMBED_DIM, n_classes=N_CLASSES,
                      alpha=0.5, beta=0.3, w_min=0.5, w_max=2.0,
                      temperature=2.0, enabled=True)
    cga  = CrossGroupAttentionWithCLS(embed_dim=EMBED_DIM, num_heads=4, dropout=0.1)

    ckpt = torch.load(ckpt_path, map_location=device)
    basedmodel.load_state_dict(ckpt['basedmodel'])
    super_token_model.load_state_dict(ckpt['super_token_model'])
    classifymodel.load_state_dict(ckpt['classifymodel'])
    ahgr.load_state_dict(ckpt['ahgr_module'])
    if ckpt.get('cga_module') is not None:
        cga.load_state_dict(ckpt['cga_module'])

    for m in [basedmodel, classifymodel, super_token_model, ahgr, cga]:
        m.to(device).eval()

    return basedmodel, classifymodel, super_token_model, memory, ahgr, cga, inner


def analyze_slide(h5_path, basedmodel, ahgr, cga, memory, inner, device):
    """
    Returns a dict with:
      before_selected_h_tilde: H̃_g of CSS-selected group (raw CGA output)
      after_selected_h_tilde:  H̃_g of CSS-selected group (AHGR-reweighted)
      before_selected_is_easy: bool (H̃_g <= 0.5)
      after_selected_is_hard:  bool (H̃_g > 0.5)
      all_h_tilde: list of H̃_g for all groups
      all_w_g:    list of w_g for all groups
      before_css_idx: which group CSS picks before reweighting
      after_css_idx:  which group CSS picks after reweighting
    """
    with h5py.File(h5_path, 'r') as f:
        features = torch.from_numpy(f['features'][:]).float().to(device)
        coords   = torch.from_numpy(f['coords'][:]).to(device)

    grp = grouping(inner.num_subbags)
    feat_groups = grp.coords_grouping(coords, features)

    with torch.no_grad():
        # Stage 0: IMM
        all_h0 = [basedmodel(fg, first=True) for fg in feat_groups]

        # Stage 1: CGA
        all_h1, _cls = cga(all_h0)

        # Compute per-group entropy and weights
        h_tildes = []
        w_gs = []
        for h in all_h1:
            h_flat = h.squeeze(1)
            z = ahgr.phi(h_flat)
            p = F.softmax(z / ahgr.temperature, dim=-1)
            entropy = -(p * torch.log(p + 1e-8)).sum(dim=-1)
            log_C = torch.log(torch.tensor(float(ahgr.n_classes), device=device))
            H_norm = float((entropy / log_C).clamp(0, 1).cpu())
            w_raw = 1.0 + (ahgr.alpha + ahgr.beta) * H_norm - ahgr.beta
            w = float(max(ahgr.w_min, min(ahgr.w_max, w_raw)))
            h_tildes.append(H_norm)
            w_gs.append(w)

        # CSS selection BEFORE AHGR: argmax of ||h_g'||
        norms_before = [float(h.norm().cpu()) for h in all_h1]
        before_idx = int(np.argmax(norms_before))

        # CSS selection AFTER AHGR: argmax of ||w_g * h_g'||
        norms_after = [w * float(h.norm().cpu()) for w, h in zip(w_gs, all_h1)]
        after_idx = int(np.argmax(norms_after))

        memory.clear_memory()

    return {
        'before_css_idx':          before_idx,
        'after_css_idx':           after_idx,
        'before_selected_h_tilde': h_tildes[before_idx],
        'after_selected_h_tilde':  h_tildes[after_idx],
        'before_selected_is_easy': h_tildes[before_idx] <= 0.5,
        'after_selected_is_hard':  h_tildes[after_idx] > 0.5,
        'css_changed':             before_idx != after_idx,
        'all_h_tilde':             h_tildes,
        'all_w_g':                 w_gs,
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[css_selection] device={device}")

    all_records = []

    for fold in range(N_FOLDS):
        print(f"\n[css_selection] fold {fold} ...", flush=True)
        result = load_models(fold, device)
        if result is None:
            continue
        basedmodel, classifymodel, super_token_model, memory, ahgr, cga, inner = result

        split_csv = os.path.join(SPLIT_BASE, f'fold_{fold}.csv')
        df = pd.read_csv(split_csv)
        test_slides = df[df['split'] == 'test']['slide_id'].tolist()
        print(f"  test slides: {len(test_slides)}", flush=True)

        for sid in test_slides:
            h5_path = os.path.join(FEAT_DIR, sid + '.h5')
            if not os.path.exists(h5_path):
                continue
            rec = analyze_slide(h5_path, basedmodel, ahgr, cga, memory, inner, device)
            rec['fold'] = fold
            rec['slide_id'] = sid
            all_records.append(rec)

        print(f"  fold {fold}: {len(all_records)} slides so far", flush=True)

    if not all_records:
        print("[css_selection] No records collected. Check checkpoint paths.")
        return

    # Aggregate statistics
    n = len(all_records)
    before_h_tildes = [r['before_selected_h_tilde'] for r in all_records]
    after_h_tildes  = [r['after_selected_h_tilde']  for r in all_records]
    before_easy_frac = sum(r['before_selected_is_easy'] for r in all_records) / n
    after_hard_frac  = sum(r['after_selected_is_hard']  for r in all_records) / n
    css_changed_frac = sum(r['css_changed'] for r in all_records) / n

    stats = {
        'n_slides': n,
        'before_ahgr': {
            'mean_h_tilde_of_selected': float(np.mean(before_h_tildes)),
            'std_h_tilde_of_selected':  float(np.std(before_h_tildes)),
            'fraction_easy_selected':   float(before_easy_frac),
            'fraction_hard_selected':   float(1.0 - before_easy_frac),
        },
        'after_ahgr': {
            'mean_h_tilde_of_selected': float(np.mean(after_h_tildes)),
            'std_h_tilde_of_selected':  float(np.std(after_h_tildes)),
            'fraction_easy_selected':   float(1.0 - after_hard_frac),
            'fraction_hard_selected':   float(after_hard_frac),
        },
        'css_changed_fraction': float(css_changed_frac),
    }

    with open(OUT_JSON, 'w') as f:
        json.dump({'stats': stats, 'records': all_records}, f, indent=2)
    print(f"\n[css_selection] Saved to {OUT_JSON}")

    # Print table
    print("\n" + "=" * 58)
    print("CSS SELECTION ANALYSIS  (TCGA-ESCA, 5-fold test sets)")
    print("=" * 58)
    print(f"  Slides analyzed: {n}")
    print()
    print(f"  {'':30s}  {'Before AHGR':>12}  {'After AHGR':>12}")
    print(f"  {'-'*56}")
    print(f"  {'Mean H̃_g of CSS-selected group':30s}  "
          f"{np.mean(before_h_tildes):>12.3f}  "
          f"{np.mean(after_h_tildes):>12.3f}")
    print(f"  {'Std H̃_g of CSS-selected group':30s}  "
          f"{np.std(before_h_tildes):>12.3f}  "
          f"{np.std(after_h_tildes):>12.3f}")
    print(f"  {'Fraction CSS selects easy group':30s}  "
          f"{before_easy_frac:>12.1%}  "
          f"{1.0 - after_hard_frac:>12.1%}")
    print(f"  {'Fraction CSS selects hard group':30s}  "
          f"{1.0 - before_easy_frac:>12.1%}  "
          f"{after_hard_frac:>12.1%}")
    print(f"\n  CSS query group changes after AHGR: {css_changed_frac:.1%} of slides")
    print("=" * 58)
    print("\n[Interpretation]")
    if np.mean(after_h_tildes) > np.mean(before_h_tildes):
        delta = np.mean(after_h_tildes) - np.mean(before_h_tildes)
        print(f"  AHGR raises mean H̃_g of CSS-selected group by +{delta:.3f}")
        print("  → CSS query shifts toward harder, more uncertain groups ✓")
    else:
        print("  WARNING: AHGR did not raise mean H̃_g of selected group")


if __name__ == '__main__':
    main()
