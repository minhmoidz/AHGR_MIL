"""
run_routing_oracle_audit.py — Inference-only mechanism audit of HIER-MIL routing.

Question: is there meaningful, recoverable group-level importance that an oracle
router could exploit beyond the frozen pipeline?

Fully reproduces the canonical HIER-MIL inference loop (run_ours.py) for a given
TCGA-Lung fold checkpoint, then replays forward passes under interventions:
    feature -> [IERPatch.reweight] -> basedmodel(IMM) per group -> cache H [1,G,512]
    -> AHGR(h, return_aux) -> CSS.stoken_forward over groups -> classifymodel
No training. IMM is run once; interventions only re-run cheap CSS+classifier.

Outputs (diagnostics/routing_oracle_audit/perfold_<fold>_*.csv):
    _groups.csv        per-group: IER-reweighted H, AHGR w/entropy, CSS affinity,
                       LOO deltas (d_margin = margin(all) - margin(without group))
    _correlations.csv  per-slide Spearman of AHGR w / AHGR entropy / CSS aff vs LOO
    _interventions.csv identity / AHGR / permuted-w / random-w / reversed-w margins

Usage:
    conda run -n gmmamba env PYTHONPATH=$PYTHONPATH MAMBA_BACKEND=native \
        python diagnostics/scripts/run_routing_oracle_audit.py --fold 0 [--limit 4]
"""

import argparse, os, sys, csv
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


def build_modules(device_name, feature_dim=1536, n_classes=2):
    a = _inner_args()
    basedmodel, classifymodel, _mem, super_token_model = create_model(a, torch.device(device_name))
    ahgr = AHGRModule(embed_dim=512, n_classes=n_classes, alpha=0.5, beta=0.3,
                      w_min=0.5, w_max=2.0, temperature=1.0, entropy_mode="linear",
                      enabled=True).to(device_name)
    ier = IERPatch(in_dim=feature_dim, n_classes=n_classes, alpha=0.5,
                   temperature=2.0, entropy_mode="linear", w_min=0.5, w_max=2.0,
                   enabled=True).to(device_name)
    return basedmodel, classifymodel, super_token_model, ahgr, ier


def load_weights(bm, cl, sm, ahgr, ier, ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu")
    for m, n in ((bm, "basedmodel"), (sm, "super_token_model"), (cl, "classifymodel")):
        m.load_state_dict(ck[n], strict=True)
    if "ahgr_module" in ck:
        ahgr.load_state_dict(ck["ahgr_module"])
    if "ier_patch_module" in ck:
        ier.load_state_dict(ck["ier_patch_module"])
    return bm, cl, sm, ahgr, ier


def group_embedding(ier, based, fg, device):
    """IESR -> IMM per group. fg is [1,M,C]. Returns [1,1,512] float32."""
    if ier.enabled:
        fg = ier(fg, return_aux=False)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        h = based(fg, first=True)
    return h.float()


def ahgr_weights(ahgr, H):
    """Apply AHGR, return (w_norm[G], H_norm[G]) from aux (guaranteed exact)."""
    h_prime, aux = ahgr(H, return_aux=True)
    return aux["weight"][0].detach(), aux["entropy"][0].detach(), h_prime


def css_affinity(sm, H):
    """Group affinity = softmax(feat·max_pool) inside CSS.  [1,G] -> [G]."""
    x = H.unsqueeze(2).view(1, -1, 512)               # [1,G,512]
    mx, _ = x.max(dim=1, keepdim=True)                # [1,1,512]
    aff = torch.bmm(x, mx.transpose(1, 2)).squeeze(-1)  # [1,G]
    aff = F.softmax(aff, dim=1)
    return aff[0].detach()


def css_logits(sm, cl, H, device):
    """H [1,G,512] -> stoken_forward on [1,G,1,512] -> classifymodel -> logits."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        x = H.unsqueeze(2).view(1, -1, 1, 512)
        sf = sm.stoken_forward(x)
        res = cl(sf)
    return res["logits"].float()


def margin_(logits, y):
    return float((logits[0, y] - logits[0, 1 - y]).item())


def pyprob_(logits, y):
    return float(F.softmax(logits, -1)[0, y].item())


def ce_(logits, y):
    return float(F.cross_entropy(logits, torch.tensor([y], device=logits.device)).item())


def spearman(a, b):
    import scipy.stats as st
    if len(a) < 2:
        return float("nan"), 1.0
    rho, p = st.spearmanr(a, b)
    return float(rho), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--splits", default=os.path.join(REPO, "splits/canonical/TCGA-Lung"))
    ap.add_argument("--featdir", default=os.path.join(REPO, "data/TCGA-Lung/all_features"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", default="diagnostics/routing_oracle_audit")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    ckpt = os.path.join(REPO, "results/canonical/TCGA-Lung",
                        f"hier_seed42_fold{args.fold}/best_model.pth")
    if not os.path.exists(ckpt):
        print(f"[ABORT] ckpt missing {ckpt}"); return
    bm, cl, sm, ahgr, ier = build_modules(args.device, feature_dim=1536, n_classes=2)
    bm, cl, sm, ahgr, ier = load_weights(bm, cl, sm, ahgr, ier, ckpt)  # 5-tuple into 5 vars is fine above
    for m in (bm, cl, sm, ahgr, ier):
        m.eval()

    os.makedirs(args.outdir, exist_ok=True)
    split_file = os.path.join(args.splits, f"fold_{args.fold}.csv")
    rows = [r for r in csv.DictReader(open(split_file)) if r.get("split") == "test"]
    if args.limit:
        rows = rows[:args.limit]
    print(f"fold {args.fold}: {len(rows)} test slides")

    from datasets.pre_input_data import grouping as _grouping
    grp = _grouping(10)
    import h5py

    g_rows, c_rows, i_rows = [], [], []

    for r in rows:
        sid = r["slide_id"]; y = int(r["label"])
        h5 = os.path.join(args.featdir, sid + ".h5")
        if not os.path.exists(h5):
            continue
        with h5py.File(h5, "r") as f:
            feats = np.array(f["features"]); coords = np.array(f["coords"])
        feats_t = torch.from_numpy(feats).float().to(device)
        coords_t = torch.from_numpy(coords).float().to(device)
        if feats_t.dim() == 2:
            feats_t = feats_t.unsqueeze(0)
        if coords_t.dim() == 2:
            coords_t = coords_t.unsqueeze(0)
        feat_groups = grp.coords_grouping(coords_t, feats_t)     # list of [1,M,C]

        Hparts = [group_embedding(ier, bm, fg, device) for fg in feat_groups]
        H = torch.cat(Hparts, dim=1)                             # [1,10,512]
        G = H.shape[1]

        # baseline: CSS+classifier on raw H (identity router)
        log_id = css_logits(sm, cl, H, device)
        m_id = margin_(log_id, y); pb = pyprob_(log_id, y)

        # learned AHGR routing
        w, Hn, Hprime = None, None, None
        Hprime_tmp = H
        hprime, aux = ahgr(H.float().to(device), return_aux=True)
        w = aux["weight"][0].detach(); han = aux["entropy"][0].detach()
        H_down = hprime
        log_r = css_logits(sm, cl, H_down, device)
        m_ahgr = margin_(log_r, y)

        aff = css_affinity(sm, H)

        # LOO (delete one group)
        dms, dprobs, dlos = [], [], []
        for gi in range(G):
            Hi = torch.cat([H[:, :gi], H[:, gi + 1:]], dim=1)
            l_lo = css_logits(sm, cl, Hi, device)
            dms.append(m_id - margin_(l_lo, y))
            dprobs.append(pb - pyprob_(l_lo, y))
            dlos.append(ce_(l_lo, y))
        dms = np.array(dms); dprobs = np.array(dprobs); dlos = np.array(dlos)

        # per-slide Spearman: learned signal vs LOO margin
        rho_a, p_a = spearman(w.cpu().numpy(), dms)
        rho_h, p_h = spearman(han.cpu().numpy(), dms)
        rho_c, p_c = spearman(aff.cpu().numpy(), dms)
        c_rows.append(dict(slide=sid, fold=args.fold, y=y, G=G,
                           rho_ahgr=rho_a, p_ahgr=p_a,
                           rho_entropy=rho_h, p_entropy=p_h,
                           rho_css=rho_c, p_css=p_c))

        # interventions
        rng = np.random.default_rng(args.fold * 100000 + len(c_rows))
        perm = torch.randperm(G).to(device)
        w_rand = torch.from_numpy(rng.uniform(w.min().item(), w.max().item(), G)).float().to(device)
        l_pm = css_logits(sm, cl, H * w[perm].unsqueeze(-1), device)
        l_rnd = css_logits(sm, cl, H * w_rand.unsqueeze(-1), device)
        l_rev = css_logits(sm, cl, H * w[torch.arange(G - 1, -1, -1)].unsqueeze(-1), device)
        i_rows.append(dict(slide=sid, fold=args.fold, y=y,
                           m_identity=m_id, m_ahgr=m_ahgr,
                           m_permuted=margin_(l_pm, y), m_random=margin_(l_rnd, y),
                           m_reversed=margin_(l_rev, y)))

        for gi in range(G):
            g_rows.append(dict(slide=sid, fold=args.fold, y=y, group=gi,
                               w_ahgr=float(w[gi]), H_entropy=float(han[gi]),
                               css_aff=float(aff[gi]),
                               d_margin=float(dms[gi]), d_prob=float(dprobs[gi]),
                               d_loss=float(dlos[gi])))

    base = os.path.join(args.outdir, f"perfold_{args.fold}")
    pd.DataFrame(g_rows).to_csv(base + "_groups.csv", index=False)
    pd.DataFrame(c_rows).to_csv(base + "_correlations.csv", index=False)
    pd.DataFrame(i_rows).to_csv(base + "_interventions.csv", index=False)
    print(f"[ok] wrote {base}_*  ({len(g_rows)} grp, {len(c_rows)} corr, {len(i_rows)} interv)")


if __name__ == "__main__":
    main()