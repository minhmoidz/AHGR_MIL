"""
P2-1: Norm distribution analysis.

Loads existing v_temp2_cga_ls_cls checkpoints for TCGA-ESCA (UNI2-h),
runs inference on test slides, and records ||h_g|| norms at three stages:
  stage0: after IMM (before CGA/AHGR)
  stage1: after CGA (before AHGR)
  stage2: after AHGR (= w_g * h_g')

Also records w_g and H_tilde_g per group.
Saves results to experiments/norm_stats.csv and prints a summary.
"""

import os
import sys
import json
import csv
import argparse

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


CKPT_BASE  = os.path.join(ROOT, 'results', 'Ours-GMMamba', 'TCGA-ESCA')
FEAT_DIR   = os.path.join(ROOT, 'data', 'TCGA-ESCA', 'TCGA-ESCA', 'features')
SPLIT_BASE = os.path.join(ROOT, 'splits', 'TCGA-ESCA')
OUT_CSV    = os.path.join(ROOT, 'experiments', 'norm_stats.csv')
VERSION    = 'v_temp2_cga_ls_cls'
N_FOLDS    = 5
EMBED_DIM  = 512
N_CLASSES  = 2
NUM_SUBBAGS = 10


def load_models(fold, device):
    ckpt_dir = os.path.join(CKPT_BASE, f'fold_{fold}', VERSION)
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


def collect_norms_for_slide(h5_path, basedmodel, ahgr, cga, memory, inner, device):
    with h5py.File(h5_path, 'r') as f:
        features = torch.from_numpy(f['features'][:]).float().to(device)
        coords   = torch.from_numpy(f['coords'][:]).to(device)

    grp = grouping(inner.num_subbags)
    feat_groups = grp.coords_grouping(coords, features)

    records = []
    with torch.no_grad():
        # Stage 0: after IMM
        all_h0 = [basedmodel(fg, first=True) for fg in feat_groups]
        norms0 = [float(h.norm().cpu()) for h in all_h0]

        # Stage 1: after CGA (pre-norm transformer, h_g' context-enriched)
        all_h1, _cls = cga(all_h0)
        norms1 = [float(h.norm().cpu()) for h in all_h1]

        # Stage 2: after AHGR (get w_g and H_norm per group)
        for g, h in enumerate(all_h1):
            h_flat = h.squeeze(1)
            z = ahgr.phi(h_flat)
            p = F.softmax(z / ahgr.temperature, dim=-1)
            entropy = -(p * torch.log(p + 1e-8)).sum(dim=-1)
            log_C = torch.log(torch.tensor(float(ahgr.n_classes), device=device))
            H_norm = float((entropy / log_C).clamp(0, 1).cpu())
            w_raw = 1.0 + (ahgr.alpha + ahgr.beta) * H_norm - ahgr.beta
            w = float(max(ahgr.w_min, min(ahgr.w_max, w_raw)))
            norm2 = float((w * h).norm().cpu())

            records.append({
                'norm_imm':  norms0[g],
                'norm_cga':  norms1[g],
                'norm_ahgr': norm2,
                'w_g':       w,
                'H_tilde':   H_norm,
            })

        memory.clear_memory()

    return records


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[norm_analysis] device={device}")

    all_records = []

    for fold in range(N_FOLDS):
        print(f"\n[norm_analysis] fold {fold} ...", flush=True)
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
            recs = collect_norms_for_slide(
                h5_path, basedmodel, ahgr, cga, memory, inner, device)
            for r in recs:
                r['fold'] = fold
                r['slide_id'] = sid
            all_records.extend(recs)

        print(f"  fold {fold} done: {len(all_records)} group records so far", flush=True)

    if not all_records:
        print("[norm_analysis] No records collected. Check checkpoint paths.")
        return

    with open(OUT_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_records[0].keys())
        writer.writeheader()
        writer.writerows(all_records)
    print(f"\n[norm_analysis] Saved {len(all_records)} records to {OUT_CSV}")

    # Print summary stats
    arr = np.array([[r['norm_imm'], r['norm_cga'], r['norm_ahgr'],
                     r['w_g'], r['H_tilde']] for r in all_records])
    labels = ['norm_imm (after IMM)', 'norm_cga (after CGA)',
              'norm_ahgr (after AHGR)', 'w_g', 'H_tilde']

    print("\n========== NORM DISTRIBUTION SUMMARY ==========")
    print(f"{'Metric':<25} {'mean':>8} {'std':>8} {'min':>8} {'max':>8}")
    print("-" * 60)
    for i, lab in enumerate(labels):
        col = arr[:, i]
        print(f"{lab:<25} {col.mean():>8.4f} {col.std():>8.4f} "
              f"{col.min():>8.4f} {col.max():>8.4f}")

    # Norm increase from IMM to AHGR
    ratio = arr[:, 2] / (arr[:, 0] + 1e-8)
    print(f"\n[AHGR/IMM norm ratio]  mean={ratio.mean():.3f}  "
          f"std={ratio.std():.3f}  min={ratio.min():.3f}  max={ratio.max():.3f}")

    # Hard vs easy group norms
    hard_mask = arr[:, 4] > 0.5
    easy_mask = ~hard_mask
    print(f"\n[Hard groups H̃>0.5 → {hard_mask.sum()} groups]")
    print(f"  mean norm_ahgr = {arr[hard_mask, 2].mean():.4f}")
    print(f"[Easy groups H̃≤0.5 → {easy_mask.sum()} groups]")
    print(f"  mean norm_ahgr = {arr[easy_mask, 2].mean():.4f}")
    print(f"\n  → Hard/Easy norm ratio = "
          f"{arr[hard_mask,2].mean() / (arr[easy_mask,2].mean()+1e-8):.3f}x")
    print("=" * 50)


if __name__ == '__main__':
    main()
