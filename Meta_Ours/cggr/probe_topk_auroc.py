"""
cggr/probe_topk_auroc.py — Stage 13 cheap probe (rewritten): does learned-phi
top-k reach the oracle AUROC headroom on fold 0, WITHOUT re-training the model?

For each HELD-OUT slide we store H, AHGR entropy/weight, and oracle delta_g.
We train phi on a train subset (concat features), then for each k in a sweep we
run the CSS+classifier on the top-k groups per selector and report slide AUROC:
oracle_delta vs phi_concat vs ahgr_entropy vs random.

This is the decisive cheap test before committing to the full 5-fold
re-training protocol: can the contribution-grounded surrogate actually recover
the +0.02 oracle ceiling at inference time?
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in (os.path.join(REPO, "Meta_Ours"), REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

from diagnostics.scripts import run_routing_audit_v2 as R  # noqa: E402
from utils.canonical_grouping import canonical_group_wsi  # noqa: E402
from cggr.features import make_zg_from_groups, fit_normalizer, normalize_features  # noqa: E402
from cggr.predictor import train_predictor, predict, train_topk_classifier  # noqa: E402

CKPT_FMT = os.path.join(REPO, "results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth")
SPLITS = os.path.join(REPO, "splits/canonical/TCGA-Lung")
FEATDIR = os.path.join(REPO, "data/TCGA-Lung/all_features")
KS = [1, 2, 3, 5, 7, 10]


@torch.no_grad()
def subset_prob(H: torch.Tensor, keep: np.ndarray, sm, clm) -> float:
    """Positive-class prob of the classifier on the selected groups only."""
    Hk = torch.cat([H[:, g:g + 1, :] for g in keep], dim=1)
    x = torch.stack([Hk[:, i:i + 1, :] for i in range(Hk.shape[1])], dim=1)
    sf = sm.stoken_forward(x)
    res = clm(sf)
    return float(torch.softmax(res["logits"], dim=-1)[0, 1])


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

    # pass 1: extract per-slide H, entropy, weight, delta, z_cat
    recs = []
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
        ent = aux["entropy"][0].float().cpu()
        _, d_true = R.loo_margin_true(H, w.to(device), sm, clm,
                                      torch.tensor([y], device=device))
        z_raw = make_zg_from_groups(fgs, expected_dim=1536).cpu()
        z_H = torch.cat([H[0].mean(0), H[0].max(0).values, H[0].std(0, unbiased=False)],
                        dim=-1).expand(H.shape[1], -1).cpu()
        z_cat = torch.cat([z_raw, z_H], dim=-1)
        recs.append(dict(H=H.cpu(), ent=ent.numpy(), w=w.numpy(),
                         d=torch.from_numpy(d_true).float().numpy(),
                         z=z_cat, y=y))
        if ri % 50 == 0:
            print(f"  extract {ri}/{len(slides)}", flush=True)

    n = len(recs)
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(n)
    train_idx = idx[:args.n_train_slides]
    held_idx = idx[args.n_train_slides:]

    # train phi
    Ztr = torch.cat([recs[i]["z"] for i in train_idx], dim=0)
    Dtr = torch.cat([torch.from_numpy(recs[i]["d"]) for i in train_idx], dim=0)
    Zva = torch.cat([recs[i]["z"] for i in held_idx], dim=0)
    Dva = torch.cat([torch.from_numpy(recs[i]["d"]) for i in held_idx], dim=0)
    mtr = Dtr.max()
    mu, sd = fit_normalizer(Ztr)
    phi = train_predictor(normalize_features(Ztr, mu, sd), (Dtr / mtr if mtr > 0 else Dtr).unsqueeze(-1),
                          normalize_features(Zva, mu, sd), (Dva / mtr if mtr > 0 else Dva).unsqueeze(-1),
                          device=device, seed=args.seed)
    s_va = predict(phi, normalize_features(Zva, mu, sd), device).squeeze(-1).numpy()

    # top-k classification surrogate (BCE: P(group in top-3 delta_g))
    tr_counts = torch.tensor([recs[i]["d"].size for i in train_idx])
    va_counts = torch.tensor([recs[i]["d"].size for i in held_idx])
    phi_topk = train_topk_classifier(
        normalize_features(Ztr, mu, sd), Dtr,
        normalize_features(Zva, mu, sd), Dva,
        k=3, train_counts=tr_counts, val_counts=va_counts,
        device=device, seed=args.seed)
    st_va = torch.sigmoid(predict(phi_topk, normalize_features(Zva, mu, sd),
                                  device)).squeeze(-1).numpy()

    # build per-slide selectors on held-out
    y_held = np.array([recs[i]["y"] for i in held_idx])
    sel = {
        "oracle_delta": [recs[i]["d"] for i in held_idx],
        "phi_concat": np.split(s_va, np.cumsum([recs[i]["d"].size for i in held_idx])[:-1]),
        "phi_topk": np.split(st_va, np.cumsum([recs[i]["d"].size for i in held_idx])[:-1]),
        "ahgr_entropy": [recs[i]["ent"] for i in held_idx],
        "random": [np.random.default_rng(args.seed + si).random(recs[i]["d"].size)
                  for si, i in enumerate(held_idx)],
    }
    # align phi split with held order
    sel["phi_concat"] = np.split(s_va, np.cumsum([recs[i]["d"].size for i in held_idx])[:-1])
    sel["phi_topk"] = np.split(st_va, np.cumsum([recs[i]["d"].size for i in held_idx])[:-1])

    print(f"\n[probe] {len(held_idx)} held-out slides, slide AUROC per k:")
    summary = {}
    for k in KS:
        row = {}
        for name, scores in sel.items():
            ps = [subset_prob(recs[i]["H"].to(device), np.argsort(-np.asarray(scores[si]))[:k],
                              sm, clm)
                  for si, i in enumerate(held_idx)]
            row[name] = roc_auc_score(y_held, ps) if len(set(y_held)) > 1 else float("nan")
        summary[str(k)] = row
        print(f"  k={k}: " + " | ".join(f"{n}={v:.4f}" for n, v in row.items()), flush=True)

    with open(os.path.join(REPO, "soict_cggr/probe_topk_auroc.json"), "w") as f:
        json.dump({"k_sweep": summary}, f, indent=2)
    print("\n[probe] saved soict_cggr/probe_topk_auroc.json", flush=True)


if __name__ == "__main__":
    main()
