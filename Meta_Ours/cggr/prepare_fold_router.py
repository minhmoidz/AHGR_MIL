"""
cggr/prepare_fold_router.py — Stage 14/15 Phase A: build the CGGR router for
one fold from the canonical AHGR checkpoint.

For fold f: load the canonical (AHGR) checkpoint, iterate the fold's TRAIN
slides, compute LOO marginal labels delta_g, train the phi_topk surrogate on
concat features (raw instance stats + H embedding stats), and save the router
to <out>/cggr_fold{f}/ (phi.pth + norm.pt + cfg.json) for use by run_ours.py
with --router cggr.

Usage (run in background; ~20-40 min per fold on CPU-heavy label gen):
  conda run -n gmmamba env PYTHONPATH=... MAMBA_BACKEND=native \
    python Meta_Ours/cggr/prepare_fold_router.py --fold 0 --out results/cggr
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
from cggr.predictor import train_topk_classifier  # noqa: E402
from cggr.router import CGGRRouter  # noqa: E402

CKPT_FMT = os.path.join(REPO, "results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth")
SPLITS = os.path.join(REPO, "splits/canonical/TCGA-Lung")
FEATDIR = os.path.join(REPO, "data/TCGA-Lung/all_features")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "results/cggr"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n-train-slides", type=int, default=0, help="0 = all train slides")
    ap.add_argument("--init_from_checkpoint", default=None,
                    help="Override the canonical checkpoint (used by Phase C "
                         "re-calibration: regenerate LOO labels from the "
                         "re-trained head).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.set_grad_enabled(True)

    import csv
    import h5py

    ck = CKPT_FMT.format(f=args.fold)
    if args.init_from_checkpoint:
        ck = args.init_from_checkpoint
    if not os.path.exists(ck):
        raise SystemExit(f"checkpoint missing: {ck}")
    bm, clm, sm, ahgr, ier = R.build_modules(args.device)
    R.load_weights(bm, clm, sm, ahgr, ier, ck)
    print(f"[cggr] using checkpoint: {ck}", flush=True)

    with open(os.path.join(SPLITS, f"fold_{args.fold}.csv")) as fh:
        slides = [r for r in csv.DictReader(fh) if r.get("split") == "train"]
    if args.limit > 0:
        slides = slides[:args.limit]
    if args.n_train_slides > 0:
        slides = slides[:args.n_train_slides]
    print(f"[cggr] fold {args.fold}: {len(slides)} train slides", flush=True)

    zs, ds, counts = [], [], []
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
        z_raw = make_zg_from_groups(fgs, expected_dim=1536).cpu()
        z_H = torch.cat([H[0].mean(0), H[0].max(0).values, H[0].std(0, unbiased=False)],
                        dim=-1).expand(H.shape[1], -1).cpu()
        z_cat = torch.cat([z_raw, z_H], dim=-1)
        zs.append(z_cat)
        ds.append(torch.from_numpy(d_true).float())
        counts.append(H.shape[1])
        if ri % 100 == 0:
            print(f"  label-gen {ri}/{len(slides)}", flush=True)

    if not zs:
        raise SystemExit("no slides processed")
    Z = torch.cat(zs, dim=0)
    D = torch.cat(ds, dim=0)
    gc = torch.tensor(counts)
    mu, sd = fit_normalizer(Z)
    Zn = normalize_features(Z, mu, sd)

    phi = train_topk_classifier(Zn, D, k=args.k, train_counts=gc,
                                device=device, seed=args.seed)

    out_dir = os.path.join(args.out, f"cggr_fold{args.fold}")
    router = CGGRRouter(phi, mu, sd, k=args.k, expected_dim=1536, device="cpu")
    router.phi = router.phi.cpu()
    router.save(out_dir)
    print(f"[cggr] router saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
