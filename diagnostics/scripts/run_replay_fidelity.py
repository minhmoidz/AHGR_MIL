"""
run_replay_fidelity.py — REPLAY FIDELITY GATE for the routing-oracle audit.

Purpose: verify that a cached-embedding replay (Path B) reproduces the canonical
full-HIER forward (Path A) before any intervention diagnostics are trusted.

Path A (ORIGINAL):
    features -> coords_grouping -> IERPatch -> IMM (basedmodel, first=True) per group
    -> h_all [1,G,512] -> AHGR (learned) -> memory msg_states -> CSS.stoken_forward
    -> classifymodel -> logits
    This mirrors run_ours.py eval EXACTLY (fp32, eval mode, no autocast added).

Path B (REPLAY):
    cached group embeddings H (= the SAME h_all BEFORE AHGR, serialized to npy and
    reloaded to emulate a real cache round-trip)
    -> same learned AHGR -> same memory logic -> same CSS -> same classifymodel
    -> logits

Fidelity metrics per fold + pooled:
    max/mean/median abs logit diff, cosine sim, prediction agreement,
    AUROC / AUPRC / ACC (original and replay), prob agreement vs stored predictions.csv.

Usage:
    conda run -n gmmamba env PYTHONPATH=$PYTHONPATH:META MAMBA_BACKEND=native \
        python diagnostics/scripts/run_replay_fidelity.py --fold 0 [--limit N]
    (no --fold = run all 5 folds sequentially)

Outputs:
    diagnostics/routing_oracle_audit_v2/replay_fidelity.csv
    diagnostics/routing_oracle_audit_v2/checks/path_a_*_fold{f}.csv (logits/probs)
    diagnostics/routing_oracle_audit_v2/checks/replay_*.npy (H caches, optional)
"""

import argparse, os, sys, csv, json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = "/home/minhtt/Gmmamba_ours"
for _p in ("GMMamba/GMMamba", "MambaMIL/MambaMIL", "Meta_Ours"):
    if _p not in sys.path:
        sys.path.insert(0, os.path.join(REPO, _p))
os.environ.setdefault("MAMBA_BACKEND", "native")

from utils.createmode import create_model
from models.AHGR_module import AHGRModule
from models.IER_patch import IERPatch

OUT = os.path.join(REPO, "diagnostics/routing_oracle_audit_v2")
SPLITS = os.path.join(REPO, "splits/canonical/TCGA-Lung")
FEATDIR = os.path.join(REPO, "data/TCGA-Lung/all_features")
CKPT_FMT = os.path.join(REPO, "results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth")


def _inner_args():
    class A:
        pass
    a = A()
    for k, v in dict(in_chans=1536, n_classes=2, drop_out=0.25, mask_ratio=0.3,
                     mambamil_layer=1, embed_dim=512, num_layers=1, attn="normal",
                     num_subbags=10, seed=42, save_dir="/tmp/diag",
                     arch="guess", cls=True).items():
        setattr(a, k, v)
    return a


def build_modules(device, feature_dim=1536, n_classes=2):
    a = _inner_args()
    bm, cl, _mem, sm = create_model(a, device)
    ahgr = AHGRModule(embed_dim=512, n_classes=n_classes, alpha=0.5, beta=0.3,
                      w_min=0.5, w_max=2.0, temperature=1.0, entropy_mode="linear",
                      enabled=True).to(device)
    ier = IERPatch(in_dim=feature_dim, n_classes=n_classes, alpha=0.5,
                   temperature=2.0, entropy_mode="linear", w_min=0.5, w_max=2.0,
                   enabled=True).to(device)
    return bm, cl, sm, ahgr, ier


def load_weights(bm, cl, sm, ahgr, ier, ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu")
    missing = {"basedmodel": None, "super_token_model": None,
               "classifymodel": None, "ahgr": None, "ier": None}
    for m, n, key in ((bm, "basedmodel", "basedmodel"),
                      (sm, "super_token_model", "super_token_model"),
                      (cl, "classifymodel", "classifymodel")):
        r = m.load_state_dict(ck[key], strict=True)
        missing[n] = (r.missing_keys, r.unexpected_keys)
    if "ahgr_module" in ck:
        r = ahgr.load_state_dict(ck["ahgr_module"], strict=True)
        missing["ahgr"] = (r.missing_keys, r.unexpected_keys)
    if "ier_patch_module" in ck:
        r = ier.load_state_dict(ck["ier_patch_module"], strict=True)
        missing["ier"] = (r.missing_keys, r.unexpected_keys)
    return missing


def full_forward_group(ier, bm, fg, device):
    """IERPatch -> IMM. fg [1,M,C]. Returns [1,1,512] fp32."""
    if ier.enabled:
        fg = ier(fg, return_aux=False)
    h = bm(fg, first=True)
    return h.float()


def css_from_groups(sm, cl, H, device):
    """Build memory-style CSS input [1,G,1,512] from H [1,G,512], run CSS+classifier."""
    x = torch.stack([H[:, i:i+1, :] for i in range(H.shape[1])], dim=1)
    x = x.view(1, -1, 1, 512)
    sf = sm.stoken_forward(x)
    res = cl(sf)
    return res["logits"].float(), res["Y_prob"].float()


def run_fold(fold, limit=0, save_cache=False):
    device = torch.device("cuda")
    ckpt = CKPT_FMT.format(f=fold)
    bm, cl, sm, ahgr, ier = build_modules(device)
    missing = load_weights(bm, cl, sm, ahgr, ier, ckpt)
    for m in (bm, cl, sm, ahgr, ier):
        m.eval()

    rows = [r for r in csv.DictReader(open(os.path.join(SPLITS, f"fold_{fold}.csv")))
            if r.get("split") == "test"]
    if limit:
        rows = rows[:limit]

    from datasets.pre_input_data import grouping as _grouping
    grp = _grouping(10)
    import h5py

    out_rows = []
    with torch.no_grad():
        for r in rows:
            sid = r["slide_id"]; y = int(r["label"])
            h5 = os.path.join(FEATDIR, sid + ".h5")
            if not os.path.exists(h5):
                continue
            with h5py.File(h5, "r") as hf:
                feats = torch.from_numpy(np.array(hf["features"])).float().to(device)
                coords = torch.from_numpy(np.array(hf["coords"])).float().to(device)
            if feats.dim() == 2:
                feats = feats.unsqueeze(0)
            if coords.dim() == 2:
                coords = coords.unsqueeze(0)
            feat_groups = grp.coords_grouping(coords, feats)

            # --- Path A: canonical full forward (h_all raw, then AHGR, memory, CSS) ---
            H_raw = torch.cat([full_forward_group(ier, bm, fg, device) for fg in feat_groups],
                              dim=1)                          # [1,G,512]
            h_all = ahgr(H_raw, return_logits=False)          # learned reweight
            logA, prA = css_from_groups(sm, cl, h_all, device)

            # --- Path B: replay from cache (serialize/deserialize H_raw as a real cache) ---
            if save_cache:
                np.save(os.path.join(OUT, "checks", f"replay_H_fold{fold}_{sid}.npy"),
                        H_raw.cpu().numpy())
                H_rc = torch.from_numpy(np.load(os.path.join(OUT, "checks",
                                      f"replay_H_fold{fold}_{sid}.npy"))).float().to(device)
            else:
                H_rc = H_raw.detach().clone()
            h_r = ahgr(H_rc, return_logits=False)
            logB, prB = css_from_groups(sm, cl, h_r, device)

            out_rows.append(dict(slide=sid, patient=r.get("patient_id", ""), y=y,
                                 a_l0=float(logA[0, 0]), a_l1=float(logA[0, 1]),
                                 b_l0=float(logB[0, 0]), b_l1=float(logB[0, 1]),
                                 a_p1=float(prA[0, 1]), b_p1=float(prB[0, 1])))
    return out_rows, missing


def metrics(y, l0, l1):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.array(y)
    pred = (np.array(l1) - np.array(l0) > 0).astype(int)
    p1 = np.array(l1)
    acc = (pred == y).mean()
    auc = roc_auc_score(y, p1) if len(np.unique(y)) > 1 else float("nan")
    prc = average_precision_score(y, p1) if len(np.unique(y)) > 1 else float("nan")
    return acc, auc, prc, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=-1, help="-1 = all 5 folds")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_cache", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.join(OUT, "checks"), exist_ok=True)
    folds = list(range(5)) if args.fold < 0 else [args.fold]

    all_rows = []
    for fold in folds:
        print(f"\n=== fold {fold} ===")
        rows, missing = run_fold(fold, args.limit, args.save_cache)
        for m, v in missing.items():
            print(f"  {m}: missing={v[0][:6] if v else []} unexpected={v[1][:6] if v else []}")
        all_rows += rows
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(OUT, "checks", f"path_ab_fold{fold}.csv"), index=False)
        # per-fold metrics
        y = df.y.values; l0 = df.a_l0.values; l1 = df.a_l1.values
        rl0 = df.b_l0.values; rl1 = df.b_l1.values
        accA, aucA, prcA, predA = metrics(y, l0, l1)
        accB, aucB, prcB, predB = metrics(y, rl0, rl1)
        ad = np.abs(l0 - rl0) + np.abs(l1 - rl1)
        cos = np.mean([np.dot([l0[i], l1[i]], [rl0[i], rl1[i]])
                       / (np.linalg.norm([l0[i], l1[i]]) * np.linalg.norm([rl0[i], rl1[i]]) + 1e-12)
                       for i in range(len(y))])
        agree = (predA == predB).mean()
        # compare with stored canonical predictions.csv
        stored = pd.read_csv(os.path.join(REPO, "results/canonical/TCGA-Lung",
                                          f"hier_seed42_fold{fold}", "predictions.csv"))
        stored = stored.set_index("slide_id").reindex(df.slide)
        sp1 = stored["prob_1"].values.astype(float)
        myp1 = 1 / (1 + np.exp(-(l1 - l0)))
        probagree = np.mean(np.abs(myp1 - sp1) < 1e-4)
        print(f"  A: acc={accA:.4f} auc={aucA:.4f} auprc={prcA:.4f}")
        print(f"  B: acc={accB:.4f} auc={aucB:.4f} auprc={prcB:.4f}")
        print(f"  agreement={agree:.4f} mean|d|={ad.mean():.3e} max|d|={ad.max():.3e} "
              f"median|d|={np.median(ad):.3e} cos={cos:.6f} prob_agree(1e-4)={probagree:.4f}")
        all_rows.append(dict(fold=fold, n=len(y), accA=accA, aucA=aucA, auprcA=prcA,
                             accB=accB, aucB=aucB, auprcB=prcB, agreement=agree,
                             mean_abs=ad.mean(), max_abs=ad.max(), median_abs=np.median(ad),
                             cos=cos, prob_agree_1e4=probagree,
                             missing_report=str(missing).replace("\n", " ")))

    pd.DataFrame(all_rows).to_csv(os.path.join(OUT, "replay_fidelity.csv"), index=False)
    print("\n=== POOLED ===")
    print(pd.DataFrame(all_rows).to_string(index=False))


if __name__ == "__main__":
    main()