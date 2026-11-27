"""
cggr/smoke_phi_alignment.py — Stage 11.5 proxy experiment for HYP-CGGR-001.

Runs on ONE fold (fold 0) of the canonical TCGA-Lung split, using the frozen
canonical checkpoint. For each test slide: build H (IMM -> AHGR reweight),
compute LOO marginals delta_g, build content features z_g from frozen
per-group instance features, train phi(z_g)->delta_g on a train subset and
measure held-out alignment rho(s_g, delta_g) vs the AHGR entropy alignment.

This is a PROXY: it verifies (1) the LOO primitive reproduces the audit
rho ≈ -0.255, and (2) phi(z_g) can predict delta_g with positive alignment.
It does NOT run the full router-integrated training loop.

Usage:
  conda run -n gmmamba env PYTHONPATH=<repo>/GMMamba/GMMamba:<repo>/MambaMIL/MambaMIL \
    MAMBA_BACKEND=native python Meta_Ours/cggr/smoke_phi_alignment.py --fold 0 --limit 200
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
from cggr.predictor import train_predictor  # noqa: E402

CKPT_FMT = os.path.join(REPO, "results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth")
SPLITS = os.path.join(REPO, "splits/canonical/TCGA-Lung")
FEATDIR = os.path.join(REPO, "data/TCGA-Lung/all_features")


def spearman(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size < 2 or b.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    ar = a.argsort()
    ri = np.empty_like(ar)
    ri[ar] = np.arange(ar.size)
    br = b.argsort()
    r2 = np.empty_like(br)
    r2[br] = np.arange(br.size)
    d = ri - r2
    return 1.0 - 6.0 * float(np.sum(d * d)) / (a.size * (a.size * a.size - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="max slides to process (0=all)")
    ap.add_argument("--n-train-slides", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.set_grad_enabled(True)  # phi training needs autograd (LOO inference is inside no_grad)

    import csv
    import h5py

    ck = CKPT_FMT.format(f=args.fold)
    if not os.path.exists(ck):
        raise SystemExit(f"checkpoint missing: {ck}")
    bm, clm, sm, ahgr, ier = R.build_modules(args.device)
    R.load_weights(bm, clm, sm, ahgr, ier, ck)

    with open(os.path.join(SPLITS, f"fold_{args.fold}.csv")) as fh:
        slides = [r for r in csv.DictReader(fh) if r.get("split") == "test"]
    if args.limit > 0:
        slides = slides[:args.limit]
    print(f"fold {args.fold}: {len(slides)} test slides", flush=True)

    rng = np.random.default_rng(args.seed)
    zs, ds, ent_corrs, phi_slide_rho = [], [], [], []
    rho_w_loo, rho_ent_loo = [], []
    w_all, d_all = [], []

    for ri, r in enumerate(slides):
        sid = r["slide_id"]
        y = int(round(float(r["label"])))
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
        G = H.shape[1]

        # AHGR weight + entropy alignment (audit path)
        with torch.no_grad():
            _, aux = ahgr(H, return_aux=True)
        w = aux["weight"][0].float().cpu()
        _, d_true = R.loo_margin_true(H, w.to(device), sm, clm,
                                      torch.tensor([y], device=device))
        d_true = torch.from_numpy(d_true).float()
        w_n, d_n = w.numpy(), d_true.numpy()
        rho_w_loo.append(spearman(w_n, d_n))
        w_all.append(w_n)
        d_all.append(d_n)

        # phi input: z_g from frozen per-group instance features
        z = make_zg_from_groups(fgs, expected_dim=1536)  # [G, 3*D]
        zs.append(z)
        ds.append(d_true)

        if ri % 50 == 0:
            print(f"  slide {ri}/{len(slides)} G={G} rho(w,d)={rho_w_loo[-1]:.3f}", flush=True)

    if not zs:
        raise SystemExit("no slides processed")
    Z = torch.cat(zs, dim=0)          # [N*G, 3*D]
    D = torch.cat(ds, dim=0)          # [N*G]
    m = D.max()
    D_norm = D / m if m > 0 else D

    print(f"\n[proxy] pooled N={(D.shape[0])} groups, "
          f"rho(AHGR weight, delta) pooled="
          f"{spearman(np.concatenate(w_all), np.concatenate(d_all)):.3f} "
          f"(audit: -0.255)", flush=True)

    # per-slide mean of AHGR rho
    mean_rho_w = float(np.nanmean(rho_w_loo))
    print(f"[proxy] per-slide mean rho(AHGR weight, delta) = {mean_rho_w:.3f} "
          f"(audit: -0.255)", flush=True)

    # train/val split by slide: use first n-train slides for train, rest for val
    # NOTE: zs/ds are ordered by slide; rebuild per-slide to split correctly.
    per_slide = [(z, d) for z, d in zip(zs, ds)]
    n_tr = min(args.n_train_slides, len(per_slide) // 2)
    rng.shuffle(per_slide)
    z_train = torch.cat([p[0] for p in per_slide[:n_tr]], dim=0)
    d_train = torch.cat([p[1] for p in per_slide[:n_tr]], dim=0)
    z_val = torch.cat([p[0] for p in per_slide[n_tr:]], dim=0)
    d_val = torch.cat([p[1] for p in per_slide[n_tr:]], dim=0)

    mtr = d_train.max()
    d_train_n = d_train / mtr if mtr > 0 else d_train
    d_val_n = d_val / mtr if mtr > 0 else d_val

    mu, sd = fit_normalizer(z_train)
    z_train_n = normalize_features(z_train, mu, sd)
    z_val_n = normalize_features(z_val, mu, sd)

    print(f"[proxy] training phi on {z_train.shape[0]} groups, "
          f"validating on {z_val.shape[0]}", flush=True)
    phi = train_predictor(z_train_n, d_train_n.unsqueeze(-1),
                          z_val_n, d_val_n.unsqueeze(-1),
                          device=device, seed=args.seed)
    from cggr.predictor import predict
    s_val = predict(phi, z_val_n, device).squeeze(-1)
    rho_phi = spearman(s_val.numpy(), d_val_n.numpy())
    print(f"[proxy] rho(phi(z_g), delta_g) held-out = {rho_phi:.3f} "
          f"(vs AHGR entropy {mean_rho_w:.3f})", flush=True)

    # report the headline proxy verdict
    print(f"\n=== PROXY VERDICT ===")
    if rho_phi > 0.0 and mean_rho_w < 0.0:
        print(f"PASS: phi alignment {rho_phi:.3f} > 0 and AHGR {mean_rho_w:.3f} < 0 "
              "-> LOO labels predictable from frozen content features.", flush=True)
    else:
        print(f"CHECK: phi={rho_phi:.3f}, AHGR={mean_rho_w:.3f} — inspect.", flush=True)


if __name__ == "__main__":
    main()
