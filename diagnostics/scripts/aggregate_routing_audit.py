"""
aggregate_routing_audit.py — aggregate per-fold routing audit CSVs into the final
diagnostic table + figure-ready numbers for ROUTING_ORACLE_AUDIT.md.

Reads diagnostics/routing_oracle_audit/perfold_<f>_{groups,correlations,interventions}.csv
and writes diagnostics/routing_oracle_audit/summary.csv (per-fold + pooled).

Mechanism findings summarized:
  1. CSS affinity peakedness (max-aff per slide).
  2. Corr of learned router (AHGR w / AHGR entropy / CSS aff) vs LOO marginal
     importance (d_margin).
  3. Intervention deltas (AHGR / permuted / random / reversed minus identity).
  4. LOO spread: how much of the final logit is driven by removing the single
     best group (delegation to max-pool ≈ 1-group effective aggregation).
"""

import os, glob
import numpy as np
import pandas as pd

OUT = "diagnostics/routing_oracle_audit"


def load(fold):
    base = os.path.join(OUT, f"perfold_{fold}")
    g = pd.read_csv(base + "_groups.csv")
    c = pd.read_csv(base + "_correlations.csv")
    i = pd.read_csv(base + "_interventions.csv")
    return g, c, i


def aggregate(fold, g, c, i):
    rows = {}
    rows["fold"] = fold

    # 1. CSS affinity peakedness
    amax = g.groupby("slide")["css_aff"].max()
    rows["aff_med_max"] = amax.median()
    rows["aff_frac_max_gt09"] = (amax > 0.9).mean()
    rows["aff_frac_max_gt05"] = (amax > 0.5).mean()
    rows["n_slides"] = len(amax)

    # 2. LOO importance spread: |d_margin| of the most impactful group vs rest
    g["abs_d"] = g["d_margin"].abs()
    g["d_frac"] = g["abs_d"] / g.groupby("slide")["abs_d"].transform("sum")
    rows["loo_top1_frac"] = g.groupby("slide")["d_frac"].max().median()
    # median |d_margin| across all groups (overall effect size)
    rows["loo_abs_d_median"] = g["abs_d"].median()

    # 3. Router-vs-importance correlation
    cc = c.dropna(subset=["rho_ahgr", "rho_entropy", "rho_css"])
    for col in ("rho_ahgr", "rho_entropy", "rho_css"):
        v = cc[col]
        rows[f"{col}_med"] = v.median()
        rows[f"{col}_gt05"] = (v.abs() > 0.5).mean()
        rows[f"{col}_p_lt01"] = (cc[col.replace("rho_", "p_")] < 0.01).mean()

    # 4. Intervention deltas
    for col, ref in (("m_ahgr", "m_identity"), ("m_permuted", "m_identity"),
                     ("m_random", "m_identity"), ("m_reversed", "m_identity")):
        rows[f"delta_{col}"] = (i[col] - i[ref]).mean()
    # accuracy proxy: fraction where m_ahgr>0 correct (y=1) or <0 (y=0)
    rows["acc_identity"] = ((i.m_identity > 0) == (i.y == 1)).mean()
    rows["acc_ahgr"] = ((i.m_ahgr > 0) == (i.y == 1)).mean()
    rows["acc_permuted"] = ((i.m_permuted > 0) == (i.y == 1)).mean()
    rows["acc_random"] = ((i.m_random > 0) == (i.y == 1)).mean()

    return rows


def main():
    folds = sorted(int(os.path.basename(p).split("_")[1])
                   for p in glob.glob(os.path.join(OUT, "perfold_*_groups.csv")))
    print(f"found folds: {folds}")
    all_rows = []
    for f in folds:
        g, c, i = load(f)
        all_rows.append(aggregate(f, g, c, i))
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()