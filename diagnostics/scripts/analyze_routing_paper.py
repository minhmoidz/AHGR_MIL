"""Paper-facing stratified analysis for the frozen routing audit.

Consumes only V3 raw CSVs, never model checkpoints. Statistical resampling is
performed at patient level so multi-slide patients remain a single unit.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr


SELECTORS = {
    "ahgr": "rho_ahgr_signed",
    "entropy": "rho_entropy_signed",
    "css": "rho_css_signed",
}


def finite(values):
    a = np.asarray(values, dtype=float)
    return a[np.isfinite(a)]


def patient_boot_mean(frame, column, reps, rng):
    p = frame[["patient", column]].dropna().groupby("patient")[column].mean()
    values = finite(p.values)
    if not values.size:
        return [float("nan"), float("nan")]
    draws = np.empty(reps, dtype=float)
    for i in range(reps):
        draws[i] = rng.choice(values, values.size, replace=True).mean()
    return np.percentile(draws, [2.5, 97.5]).tolist()


def holm_adjust(p_values):
    """Holm family-wise-error adjustment with monotonic corrected p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bootstrap-reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20260902)
    args = ap.parse_args()
    if args.bootstrap_reps < 1:
        raise SystemExit("--bootstrap-reps must be positive")

    corr = pd.read_csv(os.path.join(args.audit_dir, "_raw_corr.csv"))
    contrib = pd.read_csv(os.path.join(args.audit_dir, "_raw_con.csv"))
    full = pd.read_csv(os.path.join(args.audit_dir, "_raw_full.csv"))
    keys = ["fold", "slide", "patient", "y"]
    df = corr.merge(contrib, on=keys, validate="one_to_one")
    counts = full.groupby("patient").size().rename("patient_slide_count")
    df = df.join(counts, on="patient")

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    strata = []
    groups = [("all", "all", df)]
    groups += [("fold", str(int(k)), g) for k, g in df.groupby("fold")]
    groups += [("class", str(int(k)), g) for k, g in df.groupby("y")]
    groups += [
        ("patient_slides", "single", df[df.patient_slide_count == 1]),
        ("patient_slides", "multiple", df[df.patient_slide_count > 1]),
    ]
    for stratum, level, g in groups:
        for selector, col in SELECTORS.items():
            v = finite(g[col])
            ci = patient_boot_mean(g, col, args.bootstrap_reps, rng)
            strata.append({
                "stratum": stratum,
                "level": level,
                "selector": selector,
                "n_slides": int(len(g)),
                "n_patients": int(g.patient.nunique()),
                "n_finite": int(v.size),
                "mean_rho": float(v.mean()) if v.size else float("nan"),
                "median_rho": float(np.median(v)) if v.size else float("nan"),
                "frac_negative": float(np.mean(v < 0)) if v.size else float("nan"),
                "patient_boot_ci_lo": ci[0],
                "patient_boot_ci_hi": ci[1],
            })
    strata_df = pd.DataFrame(strata)
    strata_df.to_csv(os.path.join(args.out_dir, "routing_strata.csv"), index=False)

    comparisons = []
    for selector, col in SELECTORS.items():
        for name, mask_a, mask_b in (
            ("class_0_vs_1", df.y == 0, df.y == 1),
            ("single_vs_multislide", df.patient_slide_count == 1,
             df.patient_slide_count > 1),
        ):
            a, b = finite(df.loc[mask_a, col]), finite(df.loc[mask_b, col])
            test = mannwhitneyu(a, b, alternative="two-sided")
            comparisons.append({
                "comparison": name, "selector": selector,
                "n_a": int(a.size), "n_b": int(b.size),
                "mean_a": float(a.mean()), "mean_b": float(b.mean()),
                "mannwhitney_u": float(test.statistic),
                "p_value_unadjusted": float(test.pvalue),
            })
    comp_df = pd.DataFrame(comparisons)
    comp_df["p_value_holm"] = holm_adjust(comp_df["p_value_unadjusted"])
    comp_df.to_csv(os.path.join(args.out_dir, "routing_comparisons.csv"), index=False)

    mechanisms = []
    structure_cols = ["std_d", "range_d", "max_abs", "top1_share", "n_pos", "n_neg"]
    for selector, score_col in SELECTORS.items():
        for structure_col in structure_cols:
            pair = df[[score_col, structure_col]].dropna()
            stat = spearmanr(pair[score_col], pair[structure_col])
            mechanisms.append({
                "selector": selector, "structure": structure_col,
                "n": int(len(pair)), "spearman_rho": float(stat.statistic),
                "p_value_unadjusted": float(stat.pvalue),
            })
    mech_df = pd.DataFrame(mechanisms)
    mech_df["p_value_holm"] = holm_adjust(mech_df["p_value_unadjusted"])
    mech_df.to_csv(os.path.join(args.out_dir, "routing_structure_associations.csv"), index=False)

    summary = {
        "input_audit": os.path.abspath(args.audit_dir),
        "bootstrap_unit": "patient",
        "bootstrap_reps": args.bootstrap_reps,
        "seed": args.seed,
        "n_slides": int(len(df)),
        "n_patients": int(df.patient.nunique()),
        "n_multislide_patients": int((counts > 1).sum()),
        "warning": (
            "Input V3 per-slide correlations were produced by the historical "
            "ordinal-rank implementation. Re-run checkpoint inference with the "
            "tie-corrected engine before final submission."
        ),
    }
    with open(os.path.join(args.out_dir, "routing_paper_analysis.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
