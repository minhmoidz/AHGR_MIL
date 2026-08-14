#!/usr/bin/env python3
"""
verify_logits.py — G2: xác minh forward tái lập (dump_logits.py) khớp prediction gốc.

Với mỗi file trong pred_dir (manifest.csv chứa out_dir → predictions.csv gốc),
ghép theo slide_id và tính:
  - agree        : % slide có pred mới == pred cũ            (>= 0.99)
  - rho_non_sat  : Spearman(score_mới, prob_old) trên vùng prob_old KHÔNG bão hoà
                   trong (1e-4, 1-1e-4)                      (>= 0.999)
  - max_diff     : max |prob_1_f64 - prob_old| trên vùng không bão hoà  (< 1e-4)
  - n_score_ties : số slide có giá trị `score` trùng hạng (phải = 0)
  - old_sat / new_sat : số p==1.0 ở file gốc (float32) vs file float64 (thông tin)

Chạy:
    conda run -n gmmamba python diagnostics/scripts/verify_logits.py \
        --pred_dir diagnostics/data/pred_logits \
        --out_csv diagnostics/data/logit_verify_summary.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

import scipy.stats as st


def verify_one(pred_csv, old_csv):
    new = pd.read_csv(pred_csv)
    old = pd.read_csv(old_csv)[["slide_id", "prob", "pred"]].rename(
        columns={"pred": "old_pred", "prob": "old_prob"})
    m = new.merge(old, on="slide_id", how="inner")
    if len(m) == 0:
        return dict(slide_joined=0, note="no slide match")

    agree = float((m["pred"] == m["old_pred"]).mean())
    non = m[(m["old_prob"] > 1e-4) & (m["old_prob"] < 1 - 1e-4)]
    rho_non = float(st.spearmanr(non["score"], non["old_prob"]).statistic) if len(non) else float("nan")
    max_diff = float((non["prob_1_f64"] - non["old_prob"]).abs().max()) if len(non) else float("nan")
    return dict(
        slide_joined=len(m), pred_agree=agree,
        spearman_non_sat=round(rho_non, 6),
        max_prob_diff_non_sat=max_diff,
        n_score_dup=len(m) - m["score"].nunique(),
        old_sat_1=max(int((m["old_prob"] == 1.0).sum()), 0),
        new_sat_1=int((m["prob_1_f64"] == 1.0).sum()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", default="diagnostics/data/pred_logits")
    ap.add_argument("--out_csv", default="diagnostics/data/logit_verify_summary.csv")
    a = ap.parse_args()

    man = pd.read_csv(os.path.join(a.pred_dir, "_manifest.csv"))
    rows = []
    for _, r in man.iterrows():
        pred_csv = r["dst"]
        out_dir = r["out_dir"]
        old_csv = os.path.join(out_dir, "predictions.csv")
        if not os.path.exists(old_csv):
            rows.append(dict(dataset=r["dataset"], mode=r["mode"], seed=r["seed"],
                             fold=r["fold"], slide_joined=0, note="no old predictions.csv"))
            continue
        try:
            v = verify_one(pred_csv, old_csv)
        except Exception as e:
            v = dict(error=str(e))
        rows.append(dict(dataset=r["dataset"], mode=r["mode"], seed=r["seed"],
                         fold=r["fold"], **v))
    df = pd.DataFrame(rows)
    df.to_csv(a.out_csv, index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print("\n=== tổng hợp ngưỡng G2 ===")
    if "agree" not in df:
        return
    print("violations agree<0.99 :", int((df["agree"] < 0.99).sum()))
    print("violations rho<0.999  :", int((df["spearman_non_sat"] < 0.999).sum()))
    print("violations maxdiff>1e-4:", int((df["max_prob_diff_non_sat"] > 1e-4).sum()))
    print("violations score-dup>0 :", int((df["n_score_dup"] > 0).sum()))


if __name__ == "__main__":
    main()