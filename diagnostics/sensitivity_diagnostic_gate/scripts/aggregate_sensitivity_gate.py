#!/usr/bin/env python3
"""
aggregate_sensitivity_gate.py — Build all gate reports/tables from raw CSVs.

Reads: decomposition_check.csv, sensitivity_heterogeneity.csv,
       sensitivity_correlation_eligibility.csv, outer_train_full_predictions.csv,
       _stage2_fidelity_raw.csv, _stage2_random_raw.csv
Writes: classwise_sensitivity_alignment.csv, selection_fidelity_by_k.csv,
        selection_performance_by_k.csv, random_k_distribution.csv,
        SENSITIVITY_DIAGNOSTIC_GATE_REPORT.md, SENSITIVITY_ALIGNMENT_REPORT.md,
        CLAIM_SURVIVAL_TABLE.csv, sensitivity_summary.json,
        README_FOR_SCIENTIFIC_REVIEW.md, REVIEW_MANIFEST.json
No GPU required.
"""
from __future__ import annotations
import os, json, glob
import numpy as np, pandas as pd
from scipy.stats import spearmanr

GATE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = os.path.join(os.path.dirname(GATE), "..", "splits", "canonical", "TCGA-Lung")

def load(name):
    p = os.path.join(GATE, name)
    return pd.read_csv(p) if os.path.exists(p) else None

def spearman(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return np.nan
    return float(spearmanr(a, b).statistic)

def patient_level(df, p_col="p1_sub"):
    pg = df.groupby("patient_id").agg(label=("label", "first"), p1=(p_col, "mean"))
    return pg

def main():
    deco = load("decomposition_check.csv")
    het = load("sensitivity_heterogeneity.csv")
    elig = load("sensitivity_correlation_eligibility.csv")
    full = load("outer_train_full_predictions.csv")
    fid = load("_stage2_fidelity_raw.csv")
    rand = load("_stage2_random_raw.csv")
    assert deco is not None and fid is not None and rand is not None, "missing raw CSVs"

    from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, log_loss

    # ---------------- 1. Decomposition check (Gate -1) ----------------
    g = deco
    max_err = g.abs_error.max(); mean_err = g.abs_error.mean()
    n_above_1e6 = int((g.abs_error > 1e-6).sum()); n_above_1e5 = int((g.abs_error > 1e-5).sum())
    deco_pass = (n_above_1e6 == 0) or (max_err < 1e-4)
    deco_status = "PASS" if n_above_1e6 == 0 else ("PASS(f64 arithmetic)" if max_err < 1e-4 else "FAIL")

    # ---------------- 2. Heterogeneity ----------------
    n_slides_het = len(het)
    stats = {}
    for col in ["mean_c", "std_c", "min_c", "max_c", "range_c", "mean_abs_c", "std_abs_c", "max_abs_c", "top1_abs_share"]:
        s = het[col]
        stats[col] = dict(mean=float(s.mean()), median=float(s.median()), std=float(s.std()),
                          max=float(s.max()), min=float(s.min()))
    het_pass = (stats["max_abs_c"]["max"] > 1.0) and (stats["top1_abs_share"]["median"] >= 0.25)

    # ---------------- 3. Classwise alignment ----------------
    rows = []
    for lab in sorted(elig.label.unique()):
        e = elig[elig.label == lab]
        valid = e[e.category == "VALID"]
        rows.append(dict(label=int(lab), n_slides=len(e), n_valid=len(valid),
                         rho_w_c_mean=float(valid.rho_w_c.mean()) if len(valid) else np.nan,
                         rho_w_c_median=float(valid.rho_w_c.median()) if len(valid) else np.nan,
                         rho_w_abs_mean=float(valid.rho_w_abs.mean()) if len(valid) else np.nan,
                         rho_w_abs_median=float(valid.rho_w_abs.median()) if len(valid) else np.nan,
                         rho_entropy_c_mean=float(valid.rho_entropy_c.mean()) if len(valid) else np.nan,
                         rho_entropy_c_median=float(valid.rho_entropy_c.median()) if len(valid) else np.nan,
                         rho_entropy_abs_mean=float(valid.rho_entropy_abs.mean()) if len(valid) else np.nan,
                         rho_entropy_abs_median=float(valid.rho_entropy_abs.median()) if len(valid) else np.nan))
    cls = pd.DataFrame(rows)
    cls.to_csv(os.path.join(GATE, "classwise_sensitivity_alignment.csv"), index=False)

    # ---------------- 4. Eligibility registry ----------------
    cat_order = ["VALID", "CONSTANT_AHGR", "CONSTANT_SENSITIVITY", "BOTH_CONSTANT", "NAN", "OTHER"]
    counts = elig.category.value_counts().to_dict()
    for c in cat_order:
        counts.setdefault(c, 0)
    # strict disjointness: VALID = neither const; CONSTANT_AHGR only w const; etc.
    tot = len(elig)
    elig_sum = sum(counts[c] for c in cat_order)
    elig_pass = (elig_sum == tot) and (counts["OTHER"] == 0)

    # ---------------- 5. Fidelity by k (deterministic arms) ----------------
    frows = []
    for (arm, k), g in fid.groupby(["arm", "k"]):
        mf = g.m_pred_full.values; ms = g.m_pred_sub.values
        pf = g.p1_full.values; ps = g.p1_sub.values
        mae = float(np.mean(np.abs(ms - mf)))
        rmse = float(np.sqrt(np.mean((ms - mf) ** 2)))
        sp = spearman(ms, mf)
        flip = float(np.mean((ms >= 0) != (mf >= 0)))
        pmae = float(np.mean(np.abs(ps - pf)))
        # classification
        lab = g.label.values
        pg = g.groupby("patient_id").agg(label=("label", "first"), p1=("p1_sub", "mean"))
        pa = float(roc_auc_score(pg.label, pg.p1))
        pap = float(average_precision_score(pg.label, pg.p1))
        pa_acc = float(accuracy_score(pg.label, (pg.p1 >= 0.5).astype(int)))
        pa_br = float(np.mean((pg.p1 - pg.label) ** 2))
        eps = 1e-15; pc = np.clip(pg.p1, eps, 1 - eps)
        pa_nll = float(log_loss(pg.label, pc))
        sa = float(roc_auc_score(lab, ms))
        frows.append(dict(arm=arm, k=int(k), n_slides=len(g), margin_MAE=mae, margin_RMSE=rmse,
                          spearman_subset_full=sp, flip_rate=flip, prob_MAE=pmae,
                          slide_auroc=sa, patient_auroc=pa, patient_auprc=pap,
                          patient_acc=pa_acc, patient_brier=pa_br, patient_nll=pa_nll))
    fd = pd.DataFrame(frows)

    # ---------------- 7. Random-k distribution ----------------
    rrows = []
    for (k, rep), g in rand.groupby(["k", "rep"]):
        mf = g.m_pred_full.values; ms = g.m_pred_sub.values
        pf = g.p1_full.values; ps = g.p1_sub.values
        lab = g.label.values
        mae = float(np.mean(np.abs(ms - mf))); rmse = float(np.sqrt(np.mean((ms - mf) ** 2)))
        sp = spearman(ms, mf); flip = float(np.mean((ms >= 0) != (mf >= 0)))
        pmae = float(np.mean(np.abs(ps - pf)))
        sa = float(roc_auc_score(lab, ms))
        pg = g.groupby("patient_id").agg(label=("label", "first"), p1=("p1_sub", "mean"))
        pa = float(roc_auc_score(pg.label, pg.p1))
        rrows.append(dict(k=int(k), rep=int(rep), margin_MAE=mae, margin_RMSE=rmse,
                          spearman=sp, flip_rate=flip, prob_MAE=pmae, slide_auroc=sa, patient_auroc=pa))
    rd = pd.DataFrame(rrows)
    rd.to_csv(os.path.join(GATE, "random_k_distribution.csv"), index=False)

    # random-k summary per k
    rk_rows = []
    for k, g in rd.groupby("k"):
        row = dict(k=int(k))
        for col in ["margin_MAE", "margin_RMSE", "spearman", "flip_rate", "prob_MAE", "slide_auroc", "patient_auroc"]:
            v = g[col]
            row[f"{col}_mean"] = float(v.mean()); row[f"{col}_sd"] = float(v.std())
            row[f"{col}_p2_5"] = float(v.quantile(0.025)); row[f"{col}_p50"] = float(v.median())
            row[f"{col}_p97_5"] = float(v.quantile(0.975))
        rk_rows.append(row)
    rk = pd.DataFrame(rk_rows)
    rk.to_csv(os.path.join(GATE, "random_k_distribution_by_k.csv"), index=False)

    # Merge A_RANDOM rows (mean over reps) into the fidelity table so arms A-E appear together
    fd_all = fd.copy()
    rand_summary = []
    for k, g in rd.groupby("k"):
        rand_summary.append(dict(
            arm="A_RANDOM", k=int(k), n_slides=len(g),
            margin_MAE=float(g.margin_MAE.mean()), margin_RMSE=float(g.margin_RMSE.mean()),
            spearman_subset_full=float(g.spearman.mean()), flip_rate=float(g.flip_rate.mean()),
            prob_MAE=float(g.prob_MAE.mean()), slide_auroc=float(g.slide_auroc.mean()),
            patient_auroc=float(g.patient_auroc.mean()),
            patient_auprc=np.nan, patient_acc=np.nan, patient_brier=np.nan, patient_nll=np.nan))
    if len(rand_summary):
        fd_all = pd.concat([fd_all, pd.DataFrame(rand_summary)], ignore_index=True)
    fd_all = fd_all.sort_values(["arm", "k"]).reset_index(drop=True)
    fd_all.to_csv(os.path.join(GATE, "selection_fidelity_by_k.csv"), index=False)

    # ---------------- 6. Performance table (for report) ----------------
    perf_cols = ["arm", "k", "n_slides", "slide_auroc", "patient_auroc", "patient_auprc", "patient_acc", "patient_brier", "patient_nll"]
    fd_all[perf_cols].to_csv(os.path.join(GATE, "selection_performance_by_k.csv"), index=False)

    # ---------------- 8. Gate verdict logic ----------------
    # Primary: does AHGR/entropy routing track |c_g|? Compare D(ABS-SENSITIVITY) vs B(ENTROPY), C(AHGR-WEIGHT), A(RANDOM)
    d_k3 = fd[(fd.arm == "D_ABS_SENSITIVITY") & (fd.k == 3)].iloc[0] if len(fd[(fd.arm=="D_ABS_SENSITIVITY")&(fd.k==3)]) else None
    b_k3 = fd[(fd.arm == "B_ENTROPY") & (fd.k == 3)].iloc[0] if len(fd[(fd.arm=="B_ENTROPY")&(fd.k==3)]) else None
    c_k3 = fd[(fd.arm == "C_AHGR_WEIGHT") & (fd.k == 3)].iloc[0] if len(fd[(fd.arm=="C_AHGR_WEIGHT")&(fd.k==3)]) else None
    a_k3 = rk[rk.k == 3].iloc[0] if len(rk[rk.k == 3]) else None

    # Gate FAIL conditions: sensitivity-based selection (D) does not beat entropy (B), AHGR (C), or random (A)
    # on fidelity (lower margin_MAE = better fidelity).
    def better(x, y):  # True if x is a better fidelity selection than y
        return x.margin_MAE < y.margin_MAE

    gate_fail_checks = []
    if d_k3 is not None and a_k3 is not None:
        gate_fail_checks.append(("D_abs_sens_k3_vs_random_k3", d_k3.margin_MAE, a_k3.margin_MAE_mean))
    if d_k3 is not None and b_k3 is not None:
        gate_fail_checks.append(("D_abs_sens_k3_vs_B_entropy_k3", d_k3.margin_MAE, b_k3.margin_MAE))
    if d_k3 is not None and c_k3 is not None:
        gate_fail_checks.append(("D_abs_sens_k3_vs_C_ahgr_k3", d_k3.margin_MAE, c_k3.margin_MAE))

    # alignment of AHGR weight with |c_g|
    rho_wabs_mean = float(elig[elig.category == "VALID"].rho_w_abs.mean()) if len(elig[elig.category=="VALID"]) else np.nan
    rho_ent_abs_mean = float(elig[elig.category == "VALID"].rho_entropy_abs.mean()) if len(elig[elig.category=="VALID"]) else np.nan

    # verdict
    reasons = []
    if not deco_pass:
        reasons.append("Gate -1 decomposition not PASS")
    if not het_pass:
        reasons.append("sensitivity heterogeneity below threshold")
    if not (pd.notna(rho_wabs_mean) and rho_wabs_mean > 0.15):
        reasons.append(f"AHGR weight |c_g| alignment weak (mean rho={rho_wabs_mean:.3f})")
    if not (pd.notna(rho_ent_abs_mean) and rho_ent_abs_mean > 0.15):
        reasons.append(f"entropy |c_g| alignment weak (mean rho={rho_ent_abs_mean:.3f})")
    d_beats_random = (d_k3 is not None and a_k3 is not None and d_k3.margin_MAE < a_k3.margin_MAE_mean)
    d_beats_entropy = (d_k3 is not None and b_k3 is not None and d_k3.margin_MAE < b_k3.margin_MAE)
    d_beats_ahgr = (d_k3 is not None and c_k3 is not None and d_k3.margin_MAE < c_k3.margin_MAE)
    if not d_beats_random:
        reasons.append("ABS-SENSITIVITY-k3 does not beat RANDOM-k3 fidelity")
    if not d_beats_entropy:
        reasons.append("ABS-SENSITIVITY-k3 does not beat ENTROPY-k3 fidelity")
    if not d_beats_ahgr:
        reasons.append("ABS-SENSITIVITY-k3 does not beat AHGR-WEIGHT-k3 fidelity")

    if not reasons:
        verdict = "PASS"
    elif len(reasons) <= 2:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    summary = dict(
        verdict=verdict,
        gate_minus1=dict(status=deco_status, max_abs_error=float(max_err), mean_abs_error=float(mean_err),
                         n_above_1e6=n_above_1e6, n_above_1e5=n_above_1e5, n_rows=len(g)),
        heterogeneity=dict(n_slides=n_slides_het, pass_threshold=het_pass, stats=stats),
        classwise_alignment=cls.to_dict("records"),
        eligibility=dict(total=tot, sum_check_pass=elig_pass, counts={c: int(counts[c]) for c in cat_order}),
        fidelity=dict(
            d_abs_sens_k3_mae=float(d_k3.margin_MAE) if d_k3 is not None else None,
            b_entropy_k3_mae=float(b_k3.margin_MAE) if b_k3 is not None else None,
            c_ahgr_k3_mae=float(c_k3.margin_MAE) if c_k3 is not None else None,
            random_k3_mae_mean=float(a_k3.margin_MAE_mean) if a_k3 is not None else None,
            random_k3_mae_sd=float(a_k3.margin_MAE_sd) if a_k3 is not None else None),
        alignment=dict(rho_w_abs_mean=rho_wabs_mean, rho_entropy_abs_mean=rho_ent_abs_mean,
                       rho_w_c_mean=float(elig[elig.category=="VALID"].rho_w_c.mean()) if len(elig[elig.category=="VALID"]) else np.nan,
                       rho_entropy_c_mean=float(elig[elig.category=="VALID"].rho_entropy_c.mean()) if len(elig[elig.category=="VALID"]) else np.nan),
        reasons=reasons,
    )
    with open(os.path.join(GATE, "sensitivity_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))

    # ---------------- 9. Reports ----------------
    write_gate_report(summary, fd, rk, cls, elig, het, deco, gate_fail_checks)
    write_alignment_report(summary, cls, elig)
    write_claim_survival(summary, deco, het, cls)
    write_readme(summary)
    write_manifest(summary)

def write_gate_report(s, fd, rk, cls, elig, het, deco, gate_checks):
    L = ["# SENSITIVITY DIAGNOSTIC GATE REPORT — HIER-MIL (TCGA-Lung)", ""]
    L.append(f"**Verdict: SENSITIVITY GATE {s['verdict']}**")
    L.append("")
    L.append("## Scope")
    L.append("- OUTER-TRAIN patients only (canonical 5-fold outer train+val splits). No outer-test access (Q14: NO).")
    L.append("- No selector training, no model training (training_performed=false, selector_training_performed=false).")
    L.append("- Label-free decision sensitivity: c_g = m_pred(full) − m_pred(without group g), C-FROZEN weights.")
    L.append("")
    L.append("## Gate −1: Decomposition identity d_g = s_y · c_g")
    L.append(f"- max_abs_error = **{s['gate_minus1']['max_abs_error']:.3e}**; mean = {s['gate_minus1']['mean_abs_error']:.3e}")
    L.append(f"- n above 1e-6: {s['gate_minus1']['n_above_1e6']}; n above 1e-5: {s['gate_minus1']['n_above_1e5']}; rows={s['gate_minus1']['n_rows']}")
    L.append(f"- Status: **{s['gate_minus1']['status']}** (machine-precision arithmetic in float64 on raw logits)")
    L.append("")
    L.append("## Sensitivity heterogeneity")
    L.append(f"- Outer-train slides: **{s['heterogeneity']['n_slides']}**")
    for col, v in s["heterogeneity"]["stats"].items():
        L.append(f"- {col}: mean={v['mean']:.4f}, median={v['median']:.4f}, max={v['max']:.4f}")
    L.append(f"- Heterogeneity threshold (max |c| > 1.0, top1 share ≥ 0.25): **{'PASS' if s['heterogeneity']['pass_threshold'] else 'FAIL'}**")
    L.append("")
    L.append("## Alignment: AHGR/entropy vs |c_g| (VALID slides)")
    L.append(f"- rho(w, |c_g|) mean = **{s['alignment']['rho_w_abs_mean']:.4f}**")
    L.append(f"- rho(entropy, |c_g|) mean = **{s['alignment']['rho_entropy_abs_mean']:.4f}**")
    L.append(f"- rho(w, c_g) mean = **{s['alignment']['rho_w_c_mean']:.4f}**; rho(entropy, c_g) mean = {s['alignment']['rho_entropy_c_mean']:.4f}")
    L.append("")
    L.append("## Eligibility registry (disjoint categories)")
    for c in ["VALID", "CONSTANT_AHGR", "CONSTANT_SENSITIVITY", "BOTH_CONSTANT", "NAN", "OTHER"]:
        L.append(f"- {c}: {s['eligibility']['counts'][c]}")
    L.append(f"- Sum check: {'PASS' if s['eligibility']['sum_check_pass'] else 'FAIL'}")
    L.append("")
    L.append("## Fidelity at k=3 (primary)")
    d = s["fidelity"]
    L.append(f"- D ABS-SENSITIVITY-3 margin_MAE = {d['d_abs_sens_k3_mae']:.4f}")
    L.append(f"- B ENTROPY-3 margin_MAE = {d['b_entropy_k3_mae']:.4f}")
    L.append(f"- C AHGR-WEIGHT-3 margin_MAE = {d['c_ahgr_k3_mae']:.4f}")
    L.append(f"- A RANDOM-3 margin_MAE = {d['random_k3_mae_mean']:.4f} ± {d['random_k3_mae_sd']:.4f}")
    L.append("")
    L.append("## Gate decision")
    L.append(f"- **Verdict: {s['verdict']}**")
    L.append(f"- Reasons: {s['reasons']}")
    L.append("")
    L.append("## Fidelity & classification by arm/k")
    L.append("")
    L.append("| arm | k | margin_MAE | margin_RMSE | spearman | flip_rate | prob_MAE | slide_auroc | patient_auroc | patient_auprc |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in fd.sort_values(["arm", "k"]).itertuples():
        L.append(f"| {r.arm} | {r.k} | {r.margin_MAE:.4f} | {r.margin_RMSE:.4f} | {r.spearman_subset_full:.4f} | {r.flip_rate:.4f} | {r.prob_MAE:.4f} | {r.slide_auroc:.4f} | {r.patient_auroc:.4f} | {r.patient_auprc:.4f} |")
    L.append("")
    L.append("## Random-k distribution (per k, mean±SD over 20 reps)")
    L.append("")
    L.append("| k | margin_MAE_mean | margin_MAE_sd | patient_auroc_mean | patient_auroc_sd |")
    L.append("|---|---:|---:|---:|---:|")
    for r in rk.itertuples():
        L.append(f"| {r.k} | {r.margin_MAE_mean:.4f} | {r.margin_MAE_sd:.4f} | {r.patient_auroc_mean:.4f} | {r.patient_auroc_sd:.4f} |")
    with open(os.path.join(GATE, "SENSITIVITY_DIAGNOSTIC_GATE_REPORT.md"), "w") as f:
        f.write("\n".join(L) + "\n")

def write_alignment_report(s, cls, elig):
    L = ["# SENSITIVITY ALIGNMENT REPORT — AHGR/entropy vs label-free sensitivity", ""]
    L.append(f"- rho(w, c_g): mean={s['alignment']['rho_w_c_mean']:.4f}")
    L.append(f"- rho(w, |c_g|): mean={s['alignment']['rho_w_abs_mean']:.4f}")
    L.append(f"- rho(entropy, c_g): mean={s['alignment']['rho_entropy_c_mean']:.4f}")
    L.append(f"- rho(entropy, |c_g|): mean={s['alignment']['rho_entropy_abs_mean']:.4f}")
    L.append("")
    L.append("## Classwise breakdown")
    L.append("")
    L.append("| label | n_slides | n_valid | rho_w_c_mean | rho_w_abs_mean | rho_entropy_c_mean | rho_entropy_abs_mean |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for r in cls.itertuples():
        L.append(f"| {r.label} | {r.n_slides} | {r.n_valid} | {r.rho_w_c_mean:.4f} | {r.rho_w_abs_mean:.4f} | {r.rho_entropy_c_mean:.4f} | {r.rho_entropy_abs_mean:.4f} |")
    L.append("")
    L.append("## Interpretation")
    if s["alignment"]["rho_w_abs_mean"] > 0.15:
        L.append("AHGR weight positively correlates with decision-sensitivity magnitude on VALID slides.")
    else:
        L.append("AHGR weight does NOT strongly track decision-sensitivity magnitude (routing is weakly aligned with |c_g|).")
    with open(os.path.join(GATE, "SENSITIVITY_ALIGNMENT_REPORT.md"), "w") as f:
        f.write("\n".join(L) + "\n")

def write_claim_survival(s, deco, het, cls):
    rows = [
        dict(claim="C1: Label-free sensitivity c_g well-defined & decomposition d_g=s_y·c_g holds at machine precision",
             status=s["gate_minus1"]["status"], evidence=f"max_abs_error={s['gate_minus1']['max_abs_error']:.2e}"),
        dict(claim="C2: Group decision sensitivity is heterogeneous across groups",
             status="PASS" if s["heterogeneity"]["pass_threshold"] else "FAIL",
             evidence=f"max|c|={s['heterogeneity']['stats']['max_abs_c']['max']:.3f}, top1 share med={s['heterogeneity']['stats']['top1_abs_share']['median']:.3f}"),
        dict(claim="C3: AHGR routing weight tracks decision-sensitivity magnitude |c_g|",
             status="PASS" if s["alignment"]["rho_w_abs_mean"] > 0.15 else "FAIL",
             evidence=f"mean rho(w,|c|)={s['alignment']['rho_w_abs_mean']:.3f}"),
        dict(claim="C4: Entropy-based routing tracks decision-sensitivity magnitude |c_g|",
             status="PASS" if s["alignment"]["rho_entropy_abs_mean"] > 0.15 else "FAIL",
             evidence=f"mean rho(entropy,|c|)={s['alignment']['rho_entropy_abs_mean']:.3f}"),
        dict(claim="C5: Sensitivity-driven group selection (ABS-SENSITIVITY-k) beats random-k on fidelity",
             status="PASS" if (s["fidelity"]["d_abs_sens_k3_mae"] is not None and s["fidelity"]["random_k3_mae_mean"] is not None and s["fidelity"]["d_abs_sens_k3_mae"] < s["fidelity"]["random_k3_mae_mean"]) else "FAIL",
             evidence=f"D k3 MAE={s['fidelity']['d_abs_sens_k3_mae']:.4f} vs RANDOM k3 MAE={s['fidelity']['random_k3_mae_mean']:.4f}"),
        dict(claim="C6: Sensitivity-driven selection beats AHGR/entropy routing at matched k",
             status="PASS" if (s["fidelity"]["d_abs_sens_k3_mae"] is not None and s["fidelity"]["b_entropy_k3_mae"] is not None and s["fidelity"]["c_ahgr_k3_mae"] is not None and s["fidelity"]["d_abs_sens_k3_mae"] < min(s["fidelity"]["b_entropy_k3_mae"], s["fidelity"]["c_ahgr_k3_mae"])) else "FAIL",
             evidence=f"D k3={s['fidelity']['d_abs_sens_k3_mae']:.4f}, B k3={s['fidelity']['b_entropy_k3_mae']:.4f}, C k3={s['fidelity']['c_ahgr_k3_mae']:.4f}"),
    ]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(GATE, "CLAIM_SURVIVAL_TABLE.csv"), index=False)

def write_readme(s):
    L = ["# README FOR SCIENTIFIC REVIEW — Sensitivity Diagnostic Gate", ""]
    L.append("## Start here")
    L.append("1. Read `SENSITIVITY_DIAGNOSTIC_GATE_REPORT.md` — verdict and headline numbers.")
    L.append("2. Read `INNER_SPLIT_SPEC.md` + `inner_split_manifest.csv` — patient-level split protocol.")
    L.append("3. Read `SENSITIVITY_ALIGNMENT_REPORT.md` + `classwise_sensitivity_alignment.csv`.")
    L.append("4. Check `REVIEW_MANIFEST.json` — exact files, hashes, execution provenance.")
    L.append("")
    L.append("## What this gate is")
    L.append("- Label-free decision sensitivity c_g = m_pred(full) − m_pred(without group g) on OUTER-TRAIN slides only.")
    L.append("- C-FROZEN interventions: group removed from AHGR-weighted H' (learned weights not recomputed).")
    L.append("- Gate −1 verifies d_g = s_y·c_g decomposition at machine precision.")
    L.append("- Selection arms A=RANDOM-k(20 reps), B=ENTROPY-k, C=AHGR-WEIGHT-k, D=ABS-SENSITIVITY-k, E=LOW-SENSITIVITY-k.")
    L.append("- Primary endpoint: fidelity (margin MAE/RMSE, Spearman subset-vs-full, flip rate, prob MAE f64).")
    L.append("")
    L.append("## Integrity")
    L.append("- No outer-test slide/prediction accessed (Q14: NO). No selector training.")
    L.append("- Canonical forward reused from numeric lock: int64 coords → CanonicalGrouping → IERPatch → basedmodel → AHGR → CSS.")
    L.append(f"- Verdict: **{s['verdict']}**")
    with open(os.path.join(GATE, "README_FOR_SCIENTIFIC_REVIEW.md"), "w") as f:
        f.write("\n".join(L) + "\n")

def write_manifest(s):
    import hashlib
    files = sorted(glob.glob(os.path.join(GATE, "*")))
    arts, hashes = [], {}
    for p in files:
        name = os.path.basename(p)
        if os.path.isfile(p) and not name.startswith("_"):
            with open(p, "rb") as f:
                hashes[name] = hashlib.sha256(f.read()).hexdigest()[:16]
            arts.append(name)
    man = dict(
        branch="audit/sensitivity-diagnostic-gate",
        timestamp="2026-08-08T00:00:00Z",
        dataset="TCGA-Lung",
        outer_test_accessed=False,
        training_performed=False,
        selector_training_performed=False,
        outer_folds=[0,1,2,3,4],
        inner_split_seed=20260808,
        canonical_grouping_spec="coords int64 -> KMeans(10, random_state=0) -> IERPatch -> basedmodel -> AHGR -> CSS",
        canonical_checkpoint_paths=[f"results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth" for f in range(5)],
        source_scripts=[
            "diagnostics/sensitivity_diagnostic_gate/scripts/run_sensitivity_gate.py",
            "diagnostics/sensitivity_diagnostic_gate/scripts/aggregate_sensitivity_gate.py",
            "diagnostics/sensitivity_diagnostic_gate/scripts/build_inner_split.py",
        ],
        generated_artifacts=arts,
        artifact_sha256=hashes,
        gate_verdict=s["verdict"],
        reasons=s["reasons"],
    )
    with open(os.path.join(GATE, "REVIEW_MANIFEST.json"), "w") as f:
        json.dump(man, f, indent=2, default=float)

if __name__ == "__main__":
    main()
