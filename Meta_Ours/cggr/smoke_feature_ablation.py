"""
cggr/smoke_feature_ablation.py — Stage 12 exploratory: which z_g input best
predicts delta_g?

Compares alignment rho(phi(z_g), delta_g) for candidate input feature sets:
  A) raw instance-feature stats (mean/max/std of frozen per-group features)
  B) group-embedding stats (mean/max/std of H, the IMM output that feeds CSS)
  C) concat of both
  D) H-group-embedding stats only (baseline single-stat variants) — not here

Each uses the same phi architecture + LOO labels from the canonical fold-0
checkpoint. Goal: pick the strongest predictive input for the full 5-fold run.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (os.path.join(REPO, "Meta_Ours"), REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

from diagnostics.scripts import run_routing_audit_v2 as R  # noqa: E402
from utils.canonical_grouping import canonical_group_wsi  # noqa: E402
from cggr.features import make_zg_from_groups, fit_normalizer, normalize_features  # noqa: E402
from cggr.predictor import train_predictor, predict  # noqa: E402

CKPT_FMT = os.path.join(REPO, "results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth")
SPLITS = os.path.join(REPO, "splits/canonical/TCGA-Lung")
FEATDIR = os.path.join(REPO, "data/TCGA-Lung/all_features")


def spearman(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size < 2 or b.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    ar = a.argsort(); ri = np.empty_like(ar); ri[ar] = np.arange(ar.size)
    br = b.argsort(); r2 = np.empty_like(br); r2[br] = np.arange(br.size)
    d = ri - r2
    return 1.0 - 6.0 * float(np.sum(d * d)) / (a.size * (a.size * a.size - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-train-slides", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.set_grad_enabled(True)

    import csv
    import h5py

    ck = CKPT_FMT.format(f=args.fold)
    bm, clm, sm, ahgr, ier = R.build_modules(args.device)
    R.load_weights(bm, clm, sm, ahgr, ier, ck)

    with open(os.path.join(SPLITS, f"fold_{args.fold}.csv")) as fh:
        slides = [r for r in csv.DictReader(fh) if r.get("split") == "test"]
    if args.limit > 0:
        slides = slides[:args.limit]

    zs_raw, zs_H, ds, Hs = [], [], [], []
    for ri, r in enumerate(slides):
        sid, y = r["slide_id"], int(round(float(r["label"])))
        fn = os.path.join(FEATDIR, sid + ".h5")
        if not os.path.exists(fn):
            continue
        with h5py.File(fn, "r") as fh:
            feats = torch.from_numpy(np.array(fh["features"]))
            coords = torch.from_numpy(np.array(fh["coords"]))
        if feats.dim() == 2:
            feats = feats.unsqueeze(0)
        if coords.dim() == 2:
            coords = coords.unsqueeze(0)
        grp_res = canonical_group_wsi(feats, coords, slide_id=sid)
        fgs = [fg.to(device) for fg in grp_res.subbags]
        H = R.groups_to_H(ier, bm, fgs, device)
        with torch.no_grad():
            _, aux = ahgr(H, return_aux=True)
        w = aux["weight"][0].float().cpu()
        _, d_true = R.loo_margin_true(H, w.to(device), sm, clm,
                                      torch.tensor([y], device=device))
        d_true = torch.from_numpy(d_true).float()

        z_raw = make_zg_from_groups(fgs, expected_dim=1536).cpu()      # [G, 3*1536]
        z_H = torch.cat([H[0].mean(0), H[0].max(0).values, H[0].std(0, unbiased=False)],
                        dim=-1).expand(H.shape[1], -1).cpu()           # [G, 3*512]
        zs_raw.append(z_raw)
        zs_H.append(z_H)
        ds.append(d_true)

    ZR = torch.cat(zs_raw, dim=0)
    ZH = torch.cat(zs_H, dim=0)
    D = torch.cat(ds, dim=0)
    m = D.max()
    Dn = D / m if m > 0 else D

    per_slide = list(zip(zs_raw, zs_H, ds))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(per_slide)
    n_tr = min(args.n_train_slides, len(per_slide) // 2)

    res = {}
    featsets = {"raw_instance_stats": 0, "H_embedding_stats": 1, "concat": 2}
    for name, idx in featsets.items():
        tr_zs, tr_ds, va_zs, va_ds = [], [], [], []
        for zr, zh, d in per_slide[:n_tr]:
            tr_zs.append((zr, zh)[idx] if idx != 2 else torch.cat([zr, zh], dim=-1))
            tr_ds.append(d)
        for zr, zh, d in per_slide[n_tr:]:
            va_zs.append((zr, zh)[idx] if idx != 2 else torch.cat([zr, zh], dim=-1))
            va_ds.append(d)
        Ztr = torch.cat(tr_zs, dim=0); Dtr = torch.cat(tr_ds, dim=0)
        Zva = torch.cat(va_zs, dim=0); Dva = torch.cat(va_ds, dim=0)
        mu, sd = fit_normalizer(Ztr)
        Ztr_n = normalize_features(Ztr, mu, sd)
        Zva_n = normalize_features(Zva, mu, sd)
        phi = train_predictor(Ztr_n, Dtr.unsqueeze(-1), Zva_n, Dva.unsqueeze(-1),
                              device=device, seed=args.seed)
        s = predict(phi, Zva_n, device).squeeze(-1)
        res[name] = spearman(s.numpy(), Dva.numpy())
        print(f"[feat-abl] {name}: rho(phi, delta) held-out = {res[name]:.3f} "
              f"(dim {Ztr.shape[-1]})", flush=True)

    best = max(res, key=res.get)
    print(f"\n=== FEATURE ABLATION VERDICT ===\nbest input: {best} "
          f"(rho={res[best]:.3f})", flush=True)
    import json
    with open(os.path.join(REPO, "soict_cggr/feat_ablation.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
