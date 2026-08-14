import argparse, os, sys, csv, json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = "/home/minhtt/Gmmamba_ours"
for _p in ("GMMamba/GMMamba", "MambaMIL/MambaMIL", "Meta_Ours"):
    _d = os.path.join(REPO, _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
os.environ.setdefault("MAMBA_BACKEND", "native")

from utils.createmode import create_model
from models.AHGR_module import AHGRModule
from models.IER_patch import IERPatch

OUT = os.path.join(REPO, "diagnostics/routing_oracle_audit_v2")
SPLITS = os.path.join(REPO, "splits/canonical/TCGA-Lung")
FEATDIR = os.path.join(REPO, "data/TCGA-Lung/all_features")
CKPT_FMT = os.path.join(REPO, "results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth")

EXP_PATTERNS = [("learned", 0.5, 0.3), ("moderate", 1.0, 0.4),
                ("strong", 1.8, 0.8), ("extreme", 3.0, 1.0)]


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
    bm, clm, _mem, sm = create_model(a, device)
    ahgr = AHGRModule(embed_dim=512, n_classes=n_classes, alpha=0.5, beta=0.3,
                      w_min=0.5, w_max=2.0, temperature=1.0,
                      entropy_mode="linear", enabled=True).to(device)
    ier = IERPatch(in_dim=feature_dim, n_classes=n_classes, alpha=0.5,
                   temperature=2.0, entropy_mode="linear", w_min=0.5, w_max=2.0,
                   enabled=True).to(device)
    return bm, clm, sm, ahgr, ier


def load_weights(bm, clm, sm, ahgr, ier, cpt_path):
    c = torch.load(cpt_path, map_location="cpu")
    for m, k in ((bm, "basedmodel"), (sm, "super_token_model"), (clm, "classifymodel")):
        m.load_state_dict(c[k])
    if "ahgr_module" in c:
        ahgr.load_state_dict(c["ahgr_module"])
    if "ier_patch_module" in c:
        ier.load_state_dict(c["ier_patch_module"])
    for m in (bm, clm, sm, ahgr, ier):
        m.eval()


def groups_to_H(ier, bm, fgs, device):
    Hs = []
    with torch.inference_mode():
        for fg in fgs:
            fg = fg.float().to(device)
            if ier.enabled:
                fg = ier(fg, return_aux=False)
            Hs.append(bm(fg, first=True).float())
    return torch.cat(Hs, dim=1)


def css_from(H, sm, clm):
    x = torch.stack([H[:, i:i + 1, :] for i in range(H.shape[1])], dim=1)
    x = x.view(1, -1, 1, 512)
    sf = sm.stoken_forward(x)
    return clm(sf)["logits"].float(), sf.float()


def argmax_l(l):
    return int((l[0, 1] > l[0, 0]).item())


def mpred(l):
    return float((l[0, 1] - l[0, 0]).item())


def mtrue(l, y):
    return float((l[0, y] - l[0, 1 - y]).item())


def prob1(l):
    return float(torch.softmax(l, dim=-1)[0, 1].item())


def reweight(H, w):
    wt = torch.as_tensor(w, dtype=H.dtype, device=H.device).reshape(-1)
    if wt.numel() > 1:
        wt = wt / wt.mean()
    return H * wt.reshape(1, -1, 1)


def aff_of(H, sm):
    x = H.unsqueeze(2).view(1, -1, 512)
    mx, _ = x.max(dim=1, keepdim=True)
    return torch.bmm(x, mx.transpose(1, 2)).squeeze(-1)


def wmap_from_entropy(entropy, alpha, beta, w_min=0.5, w_max=2.0):
    Hn = entropy.reshape(1, -1)
    w = 1.0 + (alpha + beta) * Hn - beta
    return w.clamp(w_min, w_max)


def loo_margin_true(H, w, sm, clm, y):
    G = H.shape[1]
    lf, _ = css_from(reweight(H, w), sm, clm)
    full = mtrue(lf, y)
    out = np.zeros(G)
    for gi in range(G):
        keep = torch.arange(G) != gi
        Hs = H[:, keep, :]
        ws = w[keep]
        ws = ws / ws.mean()
        lk, _ = css_from(reweight(Hs, ws), sm, clm)
        out[gi] = full - mtrue(lk, y)
    return full, out


def spearman(a, b):
    from scipy import stats as st
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan"), float("nan")
    rho, p = st.spearmanr(a, b)
    return float(rho), float(p)
def run_slide(fold, sid, y, H, rng, sm, clm, ahgr, rs, mag_fold):
    """One slide. Appends rows to rs buckets; stores AHGR magnitude into mag_fold."""
    G = H.shape[1]
    with torch.no_grad():
        _, aux = ahgr(H, return_aux=True)
    ent = aux["entropy"][0].float()
    wl = aux["weight"][0].float()
    Hw = reweight(H, wl)
    l_full, sf_full = css_from(Hw, sm, clm)
    sf_f = sf_full[0, 0].float()
    aF = argmax_l(l_full)
    mFp, mFt = mpred(l_full), mtrue(l_full, y)
    pF = prob1(l_full)

    aff = torch.softmax(aff_of(Hw, sm)[0], dim=0)

    # ---- intervention blocks (decision sensitivity) ----
    perm = torch.randperm(G, device=H.device)
    rev = torch.arange(G - 1, -1, -1, device=H.device)
    wr = torch.rand(G, device=H.device)
    blocks = [
        ("identity", H),
        ("learned", Hw),
        ("permuted", reweight(H, wl[perm])),
        ("reversed", reweight(H, wl[rev])),
        ("random_m1", reweight(H, wr)),
    ]
    for name, Hin in blocks:
        lk, _ = css_from(Hin, sm, clm)
        rs["int"].append(dict(fold=fold, slide=sid, y=y, G=G, block=name,
                              m_pred=mpred(lk), m_true=mtrue(lk, y), p1=prob1(lk),
                              argmax=argmax_l(lk),
                              d_margin_pred=mpred(lk) - mFp,
                              d_margin_true=mtrue(lk, y) - mFt,
                              flip_vs_full=int(argmax_l(lk) != aF)))

    # ---- LOO on label-informed margin ----
    _, d_true = loo_margin_true(H, wl, sm, clm, y)
    wl_n, ent_n, aff_n = (wl.cpu().numpy(), ent.cpu().numpy(),
                          aff.cpu().numpy())
    r_w, p_w = spearman(wl_n, d_true)
    r_e, p_e = spearman(ent_n, d_true)
    r_c, p_c = spearman(aff_n, d_true)
    r_we, p_we = spearman(wl_n, ent_n)
    rs["cor"].append(dict(fold=fold, slide=sid, y=y, G=G,
                          rho_w_loo=r_w, p_w_loo=p_w,
                          rho_ent_loo=r_e, p_ent_loo=p_e,
                          rho_css_loo=r_c, p_css_loo=p_c,
                          rho_w_ent=r_we, p_w_ent=p_we))

    absd = np.abs(d_true)
    l1 = absd.sum()
    top1 = absd.max()
    top3 = np.sort(absd)[-3:].sum()
    rs["het"].append(dict(fold=fold, slide=sid, y=y, G=G,
                          d_loo_true_mean=float(d_true.mean()),
                          d_loo_true_std=float(d_true.std()),
                          d_loo_true_min=float(d_true.min()),
                          d_loo_true_max=float(d_true.max()),
                          l1_top1=float(top1 / l1) if l1 > 0 else float("nan"),
                          l1_top3=float(top3 / l1) if l1 > 0 else float("nan"),
                          n_pos=int((d_true > 0).sum()),
                          n_neg=int((d_true < 0).sum())))

    # ---- CSS top-k ablation (representation fidelity + decision) ----
    o_aff = torch.argsort(aff, descending=True)
    topk_rows = [("TOP1", o_aff[:1]), ("TOP2", o_aff[:2]), ("TOP3", o_aff[:3]),
                 ("BOTTOM1", o_aff[-1:])]
    for vname, idx in topk_rows:
        idx = idx.to(H.device)
        Hs = Hw[:, idx, :]
        lk, sfk = css_from(Hs, sm, clm)
        sfk_f = sfk[0, 0].float()
        cos = float(F.cosine_similarity(sfk_f.unsqueeze(0), sf_f.unsqueeze(0)).item())
        l2 = float((sfk_f - sf_f).norm().item())
        rs["topk"].append(dict(fold=fold, slide=sid, y=y, variant=vname,
                               n_keep=int(idx.numel()), cos_sf=cos, l2_sf=l2,
                               d_margin_pred=mpred(lk) - mFp, p1=prob1(lk),
                               agree_full=int(argmax_l(lk) == aF)))

    # ---- oracle subgroup selection (label-informed, diagnostic upper bound) ----
    o_d = np.argsort(d_true)[::-1].copy()
    sel = [
        ("oracle_top1", o_d[:1]), ("oracle_top2", o_d[:2]),
        ("oracle_top3", o_d[:3]), ("oracle_top5", o_d[:5]),
        ("oracle_bottom1", o_d[-1:]), ("ahgr_top1", np.array([int(wl_n.argmax())])),
        ("css_top1", np.array([int(o_aff[0].item())])),
        ("random_top1", np.array([rng.integers(0, G)])),
    ]
    for vname, idx in sel:
        idx = torch.as_tensor(np.ascontiguousarray(idx), dtype=torch.long, device=H.device)
        Hs = Hw[:, idx, :]
        lk, _ = css_from(Hs, sm, clm)
        rs["oracle"].append(dict(fold=fold, slide=sid, y=y, variant=vname,
                                 n_groups=int(idx.numel()), m_true=mtrue(lk, y),
                                 m_pred=mpred(lk), p1=prob1(lk),
                                 agree_full=int(argmax_l(lk) == aF)))

    # ---- oracle removal (drop one group, renorm kept weights) ----
    rem_choices = [("rem_top", int(o_d[0])), ("rem_bottom", int(o_d[-1])),
                   ("rem_random", int(rng.integers(0, G)))]
    for vname, gi in rem_choices:
        keep = torch.arange(G) != gi
        Hs = H[:, keep, :]
        ws = wl[keep]
        ws = ws / ws.mean()
        lk, _ = css_from(reweight(Hs, ws), sm, clm)
        rs["oracle"].append(dict(fold=fold, slide=sid, y=y, variant=vname,
                                 n_groups=G - 1, m_true=mtrue(lk, y),
                                 m_pred=mpred(lk), p1=prob1(lk),
                                 agree_full=int(argmax_l(lk) == aF)))

    # ---- decision exposure (entropy->weight map strength) ----
    for pname, alpha, beta in EXP_PATTERNS:
        wpar = wmap_from_entropy(ent, alpha, beta).reshape(-1)
        Hp = reweight(H, wpar)
        lp, _ = css_from(Hp, sm, clm)
        rs["exp"].append(dict(fold=fold, slide=sid, y=y, pattern=pname,
                              m_pred=mpred(lp), m_true=mtrue(lp, y), p1=prob1(lp),
                              flip_vs_full=int(argmax_l(lp) != aF),
                              w_max_min_ratio=float(wpar.max() / wpar.min()),
                              w_top1_share=float(wpar.max() / wpar.sum())))

    # ---- uniform-scale invariance of CSS (window is relative, global scale moot) ----
    for tname, sc in (("half", 0.5), ("double", 2.0)):
        Hsc = Hw * sc
        lsc, sfsc = css_from(Hsc, sm, clm)
        cos = float(F.cosine_similarity(sfsc[0, 0].float().unsqueeze(0),
                                        sf_f.unsqueeze(0)).item())
        rs["norm"].append(dict(fold=fold, slide=sid, y=y, treatment=tname,
                               cos_sf=cos,
                               marg_ratio=mpred(lsc) / mFp if mFp != 0 else float("nan"),
                               p1_diff=prob1(lsc) - pF))
    lid, sfi = css_from(H, sm, clm)
    cos = float(F.cosine_similarity(sfi[0, 0].float().unsqueeze(0),
                                    sf_f.unsqueeze(0)).item())
    rs["norm"].append(dict(fold=fold, slide=sid, y=y, treatment="identity",
                           cos_sf=cos,
                           marg_ratio=mpred(lid) / mFp if mFp != 0 else float("nan"),
                           p1_diff=prob1(lid) - pF))

    mag_fold.setdefault(fold, []).append(
        (float(wl.min()), float(wl.max()), float(wl.std()),
         float((ent.max() - ent.min()).item()), float(wl.max() / wl.min())))
def write_csv(rows, cols, name):
    path = os.path.join(OUT, name)
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
    print("  wrote", name, len(rows), "rows")


def order_stats(name, arr):
    a = np.asarray(arr, dtype=float)
    if a.size == 0:
        return {"name": name, "n": 0}
    p = np.percentile(a, [5, 50, 95])
    return {"name": name, "n": int(a.size), "mean": float(a.mean()),
            "median": float(p[1]), "p05": float(p[0]), "p95": float(p[2]),
            "min": float(a.min()), "max": float(a.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device)
    torch.set_grad_enabled(False)
    os.makedirs(OUT, exist_ok=True)

    from datasets.pre_input_data import grouping as _g
    import h5py

    COLS_INT = ["fold", "slide", "y", "G", "block", "m_pred", "m_true", "p1",
                "argmax", "d_margin_pred", "d_margin_true", "flip_vs_full"]
    COLS_COR = ["fold", "slide", "y", "G", "rho_w_loo", "p_w_loo",
                "rho_ent_loo", "p_ent_loo", "rho_css_loo", "p_css_loo",
                "rho_w_ent", "p_w_ent"]
    COLS_HET = ["fold", "slide", "y", "G", "d_loo_true_mean", "d_loo_true_std",
                "d_loo_true_min", "d_loo_true_max", "l1_top1", "l1_top3",
                "n_pos", "n_neg"]
    COLS_TOPK = ["fold", "slide", "y", "variant", "n_keep", "cos_sf", "l2_sf",
                 "d_margin_pred", "p1", "agree_full"]
    COLS_ORA = ["fold", "slide", "y", "variant", "n_groups", "m_true", "m_pred",
                "p1", "agree_full"]
    COLS_EXP = ["fold", "slide", "y", "pattern", "m_pred", "m_true", "p1",
                "flip_vs_full", "w_max_min_ratio", "w_top1_share"]
    COLS_NORM = ["fold", "slide", "y", "treatment", "cos_sf", "marg_ratio", "p1_diff"]

    rs = {"int": [], "cor": [], "het": [], "topk": [], "oracle": [],
          "exp": [], "norm": []}
    mag_fold = {}
    slide_count = 0

    for fold in (list(range(5)) if args.fold < 0 else [args.fold]):
        ckpt = CKPT_FMT.format(f=fold)
        if not os.path.exists(ckpt):
            print("MISSING", ckpt)
            continue
        bm, clm, sm, ahgr, ier = build_modules(device)
        load_weights(bm, clm, sm, ahgr, ier, ckpt)
        grp = _g(10)
        rows = [r for r in csv.DictReader(open(os.path.join(SPLITS, f"fold_{fold}.csv")))
                if r.get("split") == "test"]
        if args.limit:
            rows = rows[:args.limit]
        print("fold", fold, ":", len(rows), "test slides", flush=True)

        mag_min, mag_max, mag_std, mag_ent, mag_ratio = [], [], [], [], []

        for _ri, r in enumerate(rows):
            sid = r["slide_id"]
            try:
                y = int(float(r["label"]))
            except (ValueError, TypeError):
                print("bad label", r)
                continue
            fn = os.path.join(FEATDIR, sid + ".h5")
            if not os.path.exists(fn):
                print("missing features", sid)
                continue
            with h5py.File(fn, "r") as fh:
                feats = torch.from_numpy(np.array(fh["features"]))
                coords = torch.from_numpy(np.array(fh["coords"]))
            if feats.dim() == 2:
                feats = feats.unsqueeze(0)
            if coords.dim() == 2:
                coords = coords.unsqueeze(0)
            fgs = grp.coords_grouping(coords.float().to(device),
                                      feats.float().to(device))
            H = groups_to_H(ier, bm, fgs, device)
            rng = np.random.default_rng(fold * 1003 + _ri + 1)
            run_slide(fold, sid, y, H, rng, sm, clm, ahgr, rs, mag_fold)
            slide_count += 1
            if args.limit and slide_count >= args.limit:
                break
            if slide_count % 50 == 0:
                print("   ...slides done:", slide_count, flush=True)

    write_csv(rs["int"], COLS_INT, "routing_interventions.csv")
    write_csv(rs["cor"], COLS_COR, "routing_correlations.csv")
    write_csv(rs["het"], COLS_HET, "group_heterogeneity.csv")
    write_csv(rs["topk"], COLS_TOPK, "css_topk_ablation.csv")
    write_csv(rs["oracle"], COLS_ORA, "oracle_topk.csv")
    write_csv(rs["exp"], COLS_EXP, "decision_exposure.csv")
    write_csv(rs["norm"], COLS_NORM, "norm_check.csv")

    summarize(rs, mag_fold)


def summarize(rs, mag_fold):
    from sklearn.metrics import roc_auc_score, average_precision_score

    def acc_of(pred, yy):
        return float(np.mean(np.asarray(pred) == np.asarray(yy)))

    def roc(yy, sc):
        yy = np.asarray(yy, dtype=float)
        sc = np.asarray(sc, dtype=float)
        if np.unique(yy).size < 2:
            return float("nan")
        return float(roc_auc_score(yy, sc))

    def roc_pr(yy, sc):
        yy = np.asarray(yy, dtype=float)
        sc = np.asarray(sc, dtype=float)
        if np.unique(yy).size < 2:
            return float("nan")
        return float(average_precision_score(yy, sc))

    int_blk = {}
    for r in rs["int"]:
        int_blk.setdefault(r["block"], []).append(r)

    blk_res = {}
    for bname, rows in int_blk.items():
        yy = [rr["y"] for rr in rows]
        pr = [rr["p1"] for rr in rows]
        am = [rr["argmax"] for rr in rows]
        fl = [rr["flip_vs_full"] for rr in rows]
        blk_res[bname] = {
            "n": len(rows),
            "acc": acc_of(am, yy),
            "auroc_merged": roc(yy, pr),
            "auprc_merged": roc_pr(yy, pr),
            "mean_abs_dmargin": float(np.mean([abs(rr["d_margin_pred"]) for rr in rows])),
            "flip_rate_vs_learned": float(np.mean(fl)),
        }

    # correlations
    rho_w = [abs(r["rho_w_loo"]) for r in rs["cor"] if r["rho_w_loo"] == r["rho_w_loo"]]
    p_w = [r["p_w_loo"] for r in rs["cor"] if r["p_w_loo"] == r["p_w_loo"]]
    rho_e = [abs(r["rho_ent_loo"]) for r in rs["cor"] if r["rho_ent_loo"] == r["rho_ent_loo"]]
    rho_c = [abs(r["rho_css_loo"]) for r in rs["cor"] if r["rho_css_loo"] == r["rho_css_loo"]]

    # heterogeneity
    absd = []
    top1sh = []
    for r in rs["het"]:
        absd.append(r["d_loo_true_max"])
        top1sh.append(r["l1_top1"])
    absd = np.asarray(absd, dtype=float)
    top1sh = np.asarray(top1sh, dtype=float)

    # top-k css
    tk = {}
    for r in rs["topk"]:
        tk.setdefault(r["variant"], []).append(r["cos_sf"])
    tk_cos = {v: float(np.mean(a)) for v, a in tk.items()}

    # oracle
    oc = {}
    for r in rs["oracle"]:
        oc.setdefault(r["variant"], []).append(r)
    oc_res = {}
    for v, rows in oc.items():
        oc_res[v] = {"n": len(rows),
                     "acc_mtrue": float(np.mean([1.0 if ((rr["m_true"] > 0) == (int(rr["y"]) == 1)) else 0.0 for rr in rows])),
                     "mean_m_true": float(np.mean([rr["m_true"] for rr in rows]))}

    # exposure
    ex = {}
    for r in rs["exp"]:
        ex.setdefault(r["pattern"], []).append(r)
    ex_res = {}
    for p, rows in ex.items():
        yy = [int(rr["y"]) for rr in rows]
        pr = [rr["p1"] for rr in rows]
        am = [int(rr["m_pred"] > 0) for rr in rows]
        ex_res[p] = {"n": len(rows),
                     "acc": acc_of(am, yy),
                     "auroc": roc(yy, pr),
                     "flip_rate": float(np.mean([rr["flip_vs_full"] for rr in rows])),
                     "mean_abs_dmargin": float(np.mean([abs(rr["m_pred"]) for rr in rows]))}

    norm_res = {}
    for r in rs["norm"]:
        norm_res.setdefault(r["treatment"], []).append(r["cos_sf"])
    norm_cos = {v: (float(np.mean(a)), float(np.std(a))) for v, a in norm_res.items()}

    p_lt005 = [r["p_w_loo"] for r in rs["cor"]
               if isinstance(r["p_w_loo"], float) and r["p_w_loo"] == r["p_w_loo"]]

    # per-fold AHGR magnitude aggregates
    mag_stats = {}
    for f, tuples in mag_fold.items():
        if not tuples:
            continue
        arr = np.asarray(tuples, dtype=float)
        mag_stats[int(f)] = {
            "n": int(arr.shape[0]),
            "w_min_mean": float(arr[:, 0].mean()),
            "w_max_mean": float(arr[:, 1].mean()),
            "w_std_mean": float(arr[:, 2].mean()),
            "ent_spread_mean": float(arr[:, 3].mean()),
            "w_maxmin_ratio_mean": float(arr[:, 4].mean()),
            "w_maxmin_ratio_min": float(arr[:, 4].min()),
            "w_maxmin_ratio_max": float(arr[:, 4].max()),
        }

    def nanmean(x):
        x = np.asarray(x, dtype=float)
        return float(np.nanmean(x)) if np.any(~np.isnan(x)) else "-"

    summary = {
        "folds": sorted({r["fold"] for r in rs["int"]}),
        "n_slides": len({(r["fold"], r["slide"]) for r in rs["int"]}),
        "intervention_blocks": blk_res,
        "corr_w_vs_loo": {"n": len(rho_w), "mean_abs_rho_w": nanmean(rho_w),
                          "nan": int(np.sum(np.isnan(rho_w)))},
        "corr_ent_vs_loo": {"mean_abs_rho": nanmean(rho_e),
                            "nan": int(np.sum(np.isnan(rho_e)))},
        "corr_css_vs_loo": {"mean_abs_rho": nanmean(rho_c),
                            "nan": int(np.sum(np.isnan(rho_c)))},
        "p_w_loo_lt_005_pct": float(np.mean([x < 0.05 for x in p_lt005])) if p_lt005 else "-",
        "het": {"mean_abs_top1_d": float(np.mean(absd)) if absd.size else "-",
                "median_abs_top1_d": float(np.median(absd)) if absd.size else "-",
                "l1_top1_mean": float(np.mean(top1sh)) if top1sh.size else "-",
                "n_slides": int(len(rs["het"]))},
        "css_topk_cos": tk_cos,
        "oracle": oc_res,
        "exposure": ex_res,
        "norm_check": {"identity_cos": norm_cos.get("identity"),
                       "half_cos": norm_cos.get("half"),
                       "double_cos": norm_cos.get("double")},
        "ahgr_magnitude": mag_stats,
    }
    out_path = os.path.join(OUT, "summary_v2.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n==== summary_v2.json ====")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()