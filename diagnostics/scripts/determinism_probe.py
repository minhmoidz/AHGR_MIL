"""determinism_probe.py — quantify run-to-run determinism of canonical HIER forward.

Same canonical Path-A forward executed twice within one process on the same slides;
report fraction of slides where the two runs differ in logits, and the max abs logit
delta. Also compares against stored predictions.csv probabilities.

Usage:
    conda run -n gmmamba env PYTHONPATH=$PYTHONPATH:META MAMBA_BACKEND=native \
        python diagnostics/scripts/determinism_probe.py --fold 0 --limit 30
"""

import argparse, os, sys, csv
import numpy as np
import pandas as pd
import torch

REPO = "/home/minhtt/Gmmamba_ours"
for _p in ("GMMamba/GMMamba", "MambaMIL/MambaMIL", "Meta_Ours"):
    if _p not in sys.path:
        sys.path.insert(0, os.path.join(REPO, _p))
os.environ.setdefault("MAMBA_BACKEND", "native")

from utils.createmode import create_model
from models.AHGR_module import AHGRModule
from models.IER_patch import IERPatch

SPLITS = os.path.join(REPO, "splits/canonical/TCGA-Lung")
FEATDIR = os.path.join(REPO, "data/TCGA-Lung/all_features")


def _inner_args():
    class A:
        pass
    a = A()
    for k, v in dict(in_chans=1536, n_classes=2, drop_out=0.25, mask_ratio=0.3,
                     mambamil_layer=1, embed_dim=512, num_layers=1, attn="normal",
                     num_subbags=10, seed=42, save_dir="/tmp/diag",
                     arch="TCGA-Lung", cls=True).items():
        setattr(a, k, v)
    return a


def build(device):
    a = _inner_args()
    bm, cl, _m, sm = create_model(a, device)
    ahgr = AHGRModule(embed_dim=512, n_classes=2, alpha=0.5, beta=0.3,
                      w_min=0.5, w_max=2.0, temperature=1.0, entropy_mode="linear",
                      enabled=True).to(device)
    ier = IERPatch(in_dim=1536, n_classes=2, alpha=0.5, temperature=2.0,
                   entropy_mode="linear", w_min=0.5, w_max=2.0, enabled=True).to(device)
    return bm, cl, sm, ahgr, ier


def load(bm, cl, sm, ahgr, ier, ckpt):
    ck = torch.load(ckpt, map_location="cpu")
    for m, n in ((bm, "basedmodel"), (sm, "super_token_model"), (cl, "classifymodel")):
        m.load_state_dict(ck[n])
    ahgr.load_state_dict(ck["ahgr_module"])
    ier.load_state_dict(ck["ier_patch_module"])
    for m in (bm, cl, sm, ahgr, ier):
        m.eval()


def full_forward(ier, bm, ahgr, sm, cl, feat_groups, device):
    Hs = []
    for fg in feat_groups:
        if ier.enabled:
            fg = ier(fg, return_aux=False)
        Hs.append(bm(fg, first=True).float())
    H = torch.cat(Hs, dim=1)
    h = ahgr(H, return_logits=False)
    x = torch.stack([h[:, i:i+1, :] for i in range(h.shape[1])], dim=1).view(1, -1, 1, 512)
    sf = sm.stoken_forward(x)
    return cl(sf)["logits"].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--limit", type=int, default=30)
    args = ap.parse_args()
    device = torch.device("cuda")
    bm, cl, sm, ahgr, ier = build(device)
    load(bm, cl, sm, ahgr, ier,
         os.path.join(REPO, "results/canonical/TCGA-Lung",
                      f"hier_seed42_fold{args.fold}/best_model.pth"))

    from datasets.pre_input_data import grouping as _grouping
    grp = _grouping(10)
    import h5py

    rows = [r for r in csv.DictReader(open(os.path.join(SPLITS, f"fold_{args.fold}.csv")))
            if r.get("split") == "test"][: args.limit]

    stored = pd.read_csv(os.path.join(REPO, "results/canonical/TCGA-Lung",
                                      f"hier_seed42_fold{args.fold}", "predictions.csv"))
    stored = stored.set_index("slide_id")

    diffs = []
    with torch.no_grad():
        for r in rows:
            sid = r["slide_id"]
            with h5py.File(os.path.join(FEATDIR, sid + ".h5"), "r") as hf:
                feats = torch.from_numpy(np.array(hf["features"])).float().to(device)
                coords = torch.from_numpy(np.array(hf["coords"])).float().to(device)
            if feats.dim() == 2:
                feats = feats.unsqueeze(0)
            if coords.dim() == 2:
                coords = coords.unsqueeze(0)
            fg = grp.coords_grouping(coords, feats)
            l1 = full_forward(ier, bm, ahgr, sm, cl, fg, device)
            l2 = full_forward(ier, bm, ahgr, sm, cl, fg, device)
            d = (l1 - l2).abs().max().item()
            sd = 0.0
            if sid in stored.index:
                sp = stored.loc[sid, "prob_1"]
                myp = 1 / (1 + np.exp(-(l1[0, 1].item() - l1[0, 0].item())))
                sd = abs(myp - float(sp))
            diffs.append((sid, d, sd))

    df = pd.DataFrame(diffs, columns=["slide", "intra_run_max_logit_diff", "prob_diff_vs_stored"])
    print(df.to_string(index=False))
    print(f"\nslides with intra-run diff > 0: {(df.intra_run_max_logit_diff > 0).sum()} / {len(df)}")
    print(f"max intra-run diff: {df.intra_run_max_logit_diff.max():.3e}")
    print(f"median prob diff vs stored: {df.prob_diff_vs_stored.median():.3e}")


if __name__ == "__main__":
    main()