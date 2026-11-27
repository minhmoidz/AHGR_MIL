"""run_routing_audit_v3.py — final CORRECTED routing-oracle audit (V3).

Fixes vs V2:
  1. SIGNED (not |rho|) correlations between AHGR/entropy/CSS selectors and
     the label-truth group margin d_margin_true, plus MAGNITUDE correlations
     (selector vs |d_margin_true|).
  2. Oracle subsets evaluated ONLY with label-INDEPENDENT outputs
     (p1 = softmax[1], m_pred = z1 - z0).  m_true is used only to RANK groups.
  3. Patient-level metrics (mean-prob per patient) with patient-bootstrap CIs.
  4. Inference only; reuses the V2-fidelity-gated frozen model. No training.
"""
import argparse, os, sys, csv, json
import numpy as np
import pandas as pd

REPO = "/home/minhtt/Gmmamba_ours"
for _p in ("GMMamba/GMMamba", "MambaMIL/MambaMIL", "Meta_Ours"):
    _d = os.path.join(REPO, _p)
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)
# force Meta_Ours (which owns `models.AHGR_module`) ahead of any other `models`
for _p in ("Meta_Ours",):
    _d = os.path.join(REPO, _p)
    if os.path.isdir(_d):
        while _d in sys.path:
            sys.path.remove(_d)
        sys.path.insert(0, _d)
os.environ.setdefault("MAMBA_BACKEND", "native")

sys.path.insert(0, os.path.join(REPO, "diagnostics/scripts"))
import run_routing_audit_v2 as R
import run_routing_audit_v3_eval as E

OUT = os.path.join(REPO, "diagnostics/routing_oracle_audit_v3")
SPLITS = os.path.join(REPO, "splits/canonical/TCGA-Lung")
FEATDIR = os.path.join(REPO, "data/TCGA-Lung/all_features")
CKPT_FMT = os.path.join(REPO, "results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth")
V2ROOT = os.path.join(REPO, "diagnostics/routing_oracle_audit_v2")

BETA_N = 2000
RNG = np.random.default_rng(123)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def patient_map():
    """slide -> (patient_id, label) for test slides."""
    pm = {}
    for fo in range(5):
        p = os.path.join(SPLITS, f"fold_{fo}.csv")
        if not os.path.exists(p):
            continue
        with open(p) as fh:
            for r in csv.DictReader(fh):
                if r.get("split") == "test":
                    pm[r["slide_id"]] = ((r.get("patient_id") or "").strip(),
                                         int(round(float(r["label"]))))
    return pm


def save(rows, name):
    pd.DataFrame(rows).to_csv(os.path.join(OUT, name), index=False)
    print("wrote", name, len(rows), "rows")


def auroc(y, p):
    return E.eval_scores(np.asarray(y, float), np.asarray(p, float))["auroc"]


# ----------------------------------------------------------------------------
# inference pass
# ----------------------------------------------------------------------------
def main():
    global OUT, BETA_N
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT,
                    help="Output directory (use a separate directory for smoke runs).")
    ap.add_argument("--analyze-only", action="store_true",
                    help="Recompute tables from existing _raw_*.csv files.")
    ap.add_argument("--bootstrap-reps", type=int, default=BETA_N,
                    help="Patient bootstrap replicates (default: 2000).")
    args = ap.parse_args()

    OUT = os.path.abspath(args.out)
    if args.bootstrap_reps < 1:
        raise SystemExit("--bootstrap-reps must be positive")
    BETA_N = args.bootstrap_reps
    os.makedirs(OUT, exist_ok=True)
    if args.analyze_only:
        analyze()
        return

    import torch
    torch.set_grad_enabled(False)
    device = torch.device(args.device)

    from datasets.pre_input_data import grouping as _g
    import h5py

    pmap = patient_map()
    raw_full, raw_sub, raw_rem, raw_corr, raw_con, raw_rand = [], [], [], [], [], []
    folds = list(range(5)) if args.fold < 0 else [args.fold]

    for fold in folds:
        ck = CKPT_FMT.format(f=fold)
        if not os.path.exists(ck):
            print("skip missing ckpt:", ck)
            continue
        bm, clm, sm, ahgr, ier = R.build_modules(args.device)
        R.load_weights(bm, clm, sm, ahgr, ier, ck)
        grp = _g(10)
        with open(os.path.join(SPLITS, f"fold_{fold}.csv")) as fh:
            slides = [r for r in csv.DictReader(fh) if r.get("split") == "test"]
        if args.limit > 0:
            slides = slides[:args.limit]
        print(f"fold {fold}: {len(slides)} test slides", flush=True)

        for _ri, r in enumerate(slides):
            sid = r["slide_id"]
            y = int(round(float(r["label"])))
            pat, _ = pmap.get(sid, ("", y))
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
            fgs = grp.coords_grouping(coords.float().to(device), feats.float().to(device))
            H = R.groups_to_H(ier, bm, fgs, device)
            rng = np.random.default_rng(fold * 1009 + _ri + 3)
            res = E.process_slide(fold, sid, pat, y, H, ahgr, sm, clm, rng)

            f = res["full"]
            raw_full.append(dict(fold=fold, slide=sid, patient=pat, y=y,
                                 p1_full=f["p1"], m_pred_full=f["m_pred"],
                                 argmax_full=f["argmax"]))

            for s in res["sub"]:
                if "random" == str(s["variant"]):
                    continue
                raw_sub.append(dict(fold=fold, slide=sid, patient=pat, y=y,
                                    variant=s["variant"], k=s["k"], p1=s["p1"],
                                    m_pred=s["m_pred"], argmax=s["argmax"]))
            for s in res["rem"]:
                raw_rem.append(dict(fold=fold, slide=sid, patient=pat, y=y,
                                    variant=s["variant"], removed=s["removed"],
                                    p1=s["p1"], m_pred=s["m_pred"], argmax=s["argmax"],
                                    d_m_true=s["d_m_true"], d_m_pred=s["d_m_pred"],
                                    d_prob=s["d_prob"], flip=int(s["flip"])))
            c = res["corr"]
            raw_corr.append(dict(fold=fold, slide=sid, patient=pat, y=y,
                                 rho_ahgr_signed=c["ahgr_signed"], rho_ahgr_mag=c["ahgr_mag"],
                                 rho_entropy_signed=c["entropy_signed"], rho_entropy_mag=c["entropy_mag"],
                                 rho_css_signed=c["css_signed"], rho_css_mag=c["css_mag"]))
            ct = res["contrib"]
            raw_con.append(dict(fold=fold, slide=sid, patient=pat, y=y,
                                std_d=ct["std_d"], range_d=ct["range_d"],
                                max_pos=ct["max_pos"], min_neg=ct["min_neg"],
                                max_abs=ct["max_abs"], top1_share=ct["top1_share"],
                                n_pos=ct["n_pos"], n_neg=ct["n_neg"], mean_d=ct["mean_d"]))
            for s in res["rand_rep"]:
                raw_rand.append(dict(fold=fold, slide=sid, patient=pat, y=y,
                                     k=s["k"], rep=s["rep"], p1=s["p1"],
                                     m_pred=s["m_pred"]))
        print("       running total slides:", len(raw_full), flush=True)

    save(raw_full, "_raw_full.csv")
    save(raw_sub, "_raw_sub.csv")
    save(raw_rem, "_raw_rem.csv")
    save(raw_corr, "_raw_corr.csv")
    save(raw_con, "_raw_con.csv")
    save(raw_rand, "_raw_rand.csv")
    analyze()


# ----------------------------------------------------------------------------
# analysis stage
# ----------------------------------------------------------------------------
def analyze():
    df_ff = pd.read_csv(os.path.join(OUT, "_raw_full.csv"))
    df_sub = pd.read_csv(os.path.join(OUT, "_raw_sub.csv"))
    df_rem = pd.read_csv(os.path.join(OUT, "_raw_rem.csv"))
    df_cor = pd.read_csv(os.path.join(OUT, "_raw_corr.csv"))
    df_con = pd.read_csv(os.path.join(OUT, "_raw_con.csv"))
    df_rand = pd.read_csv(os.path.join(OUT, "_raw_rand.csv"))
    S = {}

    # ---- 1. signed & magnitude correlations, pooled + per fold ----
    sel = {"ahgr": ("rho_ahgr_signed", "rho_ahgr_mag"),
           "entropy": ("rho_entropy_signed", "rho_entropy_mag"),
           "css": ("rho_css_signed", "rho_css_mag")}
    pooled = {}
    for s2, (cs, cm2) in sel.items():
        v = df_cor[cs].dropna().values
        m = df_cor[cm2].dropna().values
        pooled[s2] = dict(n=int(v.size),
                          mean=_f(v.mean()), median=_f(np.median(v)),
                          iqr25=_f(np.percentile(v, 25)), iqr75=_f(np.percentile(v, 75)),
                          frac_pos=_f(np.mean(v > 0)), frac_gt03=_f(np.mean(v > 0.3)),
                          frac_gt05=_f(np.mean(v > 0.5)), frac_neg=_f(np.mean(v < 0)),
                          frac_lt_03=_f(np.mean(v < -0.3)), frac_lt_05=_f(np.mean(v < -0.5)),
                          mag_mean=_f(m.mean()))
    S["signed_pooled"] = pooled
    # Patient-cluster bootstrap: multi-slide patients are one sampling unit.
    for k, (us, _um) in sel.items():
        patient_values = (
            df_cor[["patient", us]].dropna()
            .groupby("patient", as_index=False)[us].mean()[us].values
        )
        bs = [np.mean(RNG.choice(patient_values, patient_values.size))
              for _ in range(BETA_N)]
        S.setdefault("signed_boot95", {})[k] = [_f(np.percentile(bs, 2.5)),
                                               _f(np.percentile(bs, 97.5))]
    S["signed_bootstrap_unit"] = "patient"
    S["signed_bootstrap_replicates"] = BETA_N

    pfold = []
    for fo, g in df_cor.groupby("fold"):
        row = dict(fold=int(fo), n=len(g))
        for k, (us, cm) in sel.items():
            v = g[us].dropna().values
            row[f"{k}_mean"] = _f(v.mean())
            row[f"{k}_median"] = _f(np.median(v))
            row[f"{k}_pos"] = _f(np.mean(v > 0))
            row[f"{k}_mag"] = _f(g[cm].dropna().mean())
        pfold.append(row)
    S["per_fold_signed"] = pfold
    save(pfold, "signed_correlations.csv")

    # ---- 1b. direction vs magnitude ----
    dm = []
    for k, (cs, cm) in sel.items():
        v = df_cor[cs].dropna()
        m = df_cor[cm].dropna()
        dm.append(dict(selector=k, n=len(v),
                       absrho_signed=_f(np.mean(np.abs(v))),
                       absrho_magnitude=_f(np.mean(np.abs(m))),
                       signed_med=_f(np.median(v)), magnitude_med=_f(np.median(m))))
    S["direction_vs_magnitude"] = dm
    save(dm, "direction_vs_magnitude_correlations.csv")

    # ---- 2. valid oracle top-k (label-independent) ----
    vt = []
    for (v, k), g in df_sub.groupby(["variant", "k"]):
        m = E.eval_scores(g.y.values, g.p1.values)
        vt.append(dict(variant=str(v), k=int(k), n=len(g),
                       **{kk: _f(x) for kk, x in m.items()}))
    S["oracle_valid_metrics"] = vt
    save(vt, "oracle_topk_valid_metrics.csv")

    # random-k interval (R=20 per k), pooled auroc per rep
    rc = []
    for k, g in df_rand.groupby("k"):
        a = []
        for rep, h in g.groupby("rep"):
            a.append(auroc(h.y.values, h.p1.values))
        a = np.asarray(a)
        rc.append(dict(k=int(k), auroc_mean=_f(a.mean()),
                       ci_lo=_f(np.percentile(a, 2)), ci_hi=_f(np.percentile(a, 98)),
                       n_reps=int(a.size)))
    S["random_interval_per_k"] = rc
    save(rc, "random_interval_per_k.csv")

    # ---- 3. removal ----
    rv = []
    for v, g in df_rem.groupby("variant"):
        rv.append(dict(variant=v, n=len(g),
                       mean_dm_true=_f(g.d_m_true.mean()),
                       mean_dm_pred=_f(g.d_m_pred.mean()),
                       mean_dprob=_f(g.d_prob.mean()),
                       flip_rate=_f(g.flip.mean())))
    S["removal"] = rv
    save(rv, "oracle_removal.csv")

    # ---- 4. group contribution structure ----
    gs = []
    for fo, g in df_con.groupby("fold"):
        gs.append(dict(fold=int(fo), n=len(g),
                       mean_std=_f(g.std_d.mean()), mean_range=_f(g.range_d.mean()),
                       mean_maxpos=_f(g.max_pos.mean()), mean_minneg=_f(g.min_neg.mean()),
                       mean_maxabs=_f(g.max_abs.mean()), mean_top1=_f(g.top1_share.mean()),
                       mean_npos=_f(g.n_pos.mean()), mean_nneg=_f(g.n_neg.mean())))
    S["group_structure_by_fold"] = gs
    S["group_classes"] = dict(
        frac_evidence=_f(np.mean(df_con.n_pos > df_con.n_neg)),
        frac_counter=_f(np.mean(df_con.n_neg > df_con.n_pos)),
        frac_balanced=_f(np.mean(df_con.n_pos == df_con.n_neg)))
    save(gs, "group_contribution_structure.csv")

    # ---- 5. structural vs scalar ----
    S["structural_vs_scalar"] = structural_vs_scalar(df_sub, df_ff)

    # ---- 6. patient level ----
    S["patient_level"] = patient_level()

    with open(os.path.join(OUT, "summary_v3.json"), "w") as fh:
        json.dump(S, fh, indent=2)
    print("summary_v3.json written")


def structural_vs_scalar(df_sub, df_ff):
    m = df_sub.merge(df_ff[["slide", "p1_full", "argmax_full", "m_pred_full"]],
                     on="slide", how="left")
    m["d_p1"] = np.abs(m["p1"] - m["p1_full"])
    m["d_m_pred"] = np.abs(m["m_pred"] - m["m_pred_full"])
    m["flip"] = (m["argmax"] != m["argmax_full"]).astype(int)
    out = []
    for (v, k), g in m.groupby(["variant", "k"]):
        out.append(dict(kind="structural", variant=f"{v}_k{k}", n=len(g),
                        auroc=_f(auroc(g.y.values, g.p1.values)),
                        flip_rate=_f(g.flip.mean()), mean_dp1=_f(g.d_p1.mean()),
                        mean_dm=_f(g.d_m_pred.mean())))
    save(out, "structural_vs_scalar_interventions.csv")
    return out


def patient_level():
    df_ff = pd.read_csv(os.path.join(OUT, "_raw_full.csv"))
    df_sub = pd.read_csv(os.path.join(OUT, "_raw_sub.csv"))
    pmap = patient_map()

    v2i = pd.read_csv(os.path.join(V2ROOT, "routing_interventions.csv"))
    v2e = pd.read_csv(os.path.join(V2ROOT, "decision_exposure.csv"))

    series = {}
    series["full"] = df_ff.set_index("slide")["p1_full"]
    for blk in ("identity", "permuted", "reversed"):
        d = v2i[v2i.block == blk].set_index("slide")["p1"]
        series[f"scalar_{blk}"] = d
    for pat in ("strong", "extreme"):
        d = v2e[v2e.pattern == pat].set_index("slide")["p1"]
        series[f"scalar_{pat}"] = d
    for sel in ("oracle_support", "oracle_influence", "ahgr", "css"):
        for k in (1, 3, 5, 10):
            d = df_sub[(df_sub.variant == sel) & (df_sub.k == k)].set_index("slide")["p1"]
            series[f"{sel}_{k}"] = d

    def agg_patient(ser):
        t = ser.reset_index()
        t.columns = ["slide", "p1"]
        t["patient"] = t["slide"].map(lambda s: pmap.get(s, ("", 0))[0])
        t["y"] = t["slide"].map(lambda s: pmap.get(s, ("", 0))[1])
        t = t[t["patient"] != ""]
        return t.groupby("patient").agg(y=("y", "first"), p1=("p1", "mean"))

    rows, store = [], {}
    for name, s in series.items():
        g = agg_patient(s)
        if g.empty:
            continue
        m = E.eval_scores(g["y"].values.astype(float), g["p1"].values.astype(float))
        rows.append(dict(variant=name, n_patients=len(g),
                         **{k: _f(x) for k, x in m.items()}))
        store[name] = g

    fullg = store.get("full")
    contrasts = ["scalar_identity", "scalar_permuted", "scalar_reversed",
                 "oracle_support_3", "oracle_support_10"]
    boot = []
    if fullg is not None:
        fy = fullg["y"].values.astype(float)
        fp = fullg["p1"].values.astype(float)
        for c in contrasts:
            if c not in store:
                continue
            cg = store[c].reindex(fullg.index)
            cy = cg["y"].dropna().values.astype(float)
            cp = cg["p1"].dropna().values.astype(float)
            if len(cy) < 20:
                continue
            n = len(cy)
            deltas = []
            for _ in range(BETA_N):
                idx = RNG.integers(0, n, n)
                deltas.append(auroc(fy[idx], fp[idx]) - auroc(cy[idx], cp[idx]))
            deltas = np.asarray(deltas)
            boot.append(dict(variant=c, delta_auroc=_f(auroc(fy, fp) - auroc(cy, cp)),
                             ci95_lo=_f(np.percentile(deltas, 2.5)),
                             ci95_hi=_f(np.percentile(deltas, 97.5)),
                             n_patients=n))
    save(rows, "patient_level_interventions.csv")
    save(boot, "patient_bootstrap.csv")
    return dict(table=rows, bootstrap=boot)


if __name__ == "__main__":
    main()
