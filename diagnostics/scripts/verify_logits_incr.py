#!/usr/bin/env python3
"""verify_logits_incr.py — spot-check từng file pred_logits đã ghi (chạy song song với dump).

Dùng map /tmp/opencode/logit_map.json (filename -> run_dir) để tìm predictions.csv gốc,
rồi kiểm tra G2 per-run. Dừng (exit 2) nếu có vi phạm ngưỡng — báo sớm thay vì đợi 46/46.

Chạy: conda run -n gmmamba python diagnostics/scripts/verify_logits_incr.py
"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np, pandas as pd, scipy.stats as st

ROOT = '/tmp/opencode'


def verify(pred_csv, old_csv):
    new = pd.read_csv(pred_csv)
    old = pd.read_csv(old_csv)[["slide_id", "prob", "pred"]].rename(
        columns={"pred": "old_pred", "prob": "old_prob"})
    m = new.merge(old, on="slide_id", how="inner")
    if len(m) == 0:
        return dict(joined=0, error="no match")
    non = m[(m["old_prob"] > 1e-4) & (m["old_prob"] < 1 - 1e-4)]
    agree = (m["pred"] == m["old_pred"]).mean()
    rho = st.spearmanr(non["score"], non["old_prob"]).statistic if len(non) else float("nan")
    md = (non["prob_1_f64"] - non["old_prob"]).abs().max() if len(non) else float("nan")
    return dict(joined=len(m), agree=agree, rho=rho, maxdiff=md,
                score_dup=len(m) - m["score"].nunique())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="/tmp/opencode/logit_map.json")
    ap.add_argument("--pred_dir", default="diagnostics/data/pred_logits")
    ap.add_argument("--check", action="store_true", help="exit 2 nếu vi phạm ngưỡng")
    a = ap.parse_args()
    mmap = json.load(open(a.map))
    files = sorted(f for f in glob.glob(os.path.join(a.pred_dir, "*.csv"))
                   if not os.path.basename(f).startswith("_"))
    if not files:
        print("chưa có file nào"); return
    bad = []
    for f in files:
        bn = os.path.basename(f)
        run_dir = mmap.get(bn)
        if not run_dir:
            print(f"? không tìm thấy run_dir cho {bn}"); continue
        old = os.path.join(run_dir, "predictions.csv")
        try:
            v = verify(f, old)
            viol = not (v["agree"] >= 0.99 and v["rho"] >= 0.999
                        and v["maxdiff"] < 1e-4 and v["score_dup"] == 0)
            flag = "  <-- VI PHẠM" if viol else ""
            if viol:
                bad.append((bn, v))
            print(f"  {bn:<46} n={v['joined']} agree={v['agree']:.4f} "
                  f"rho={v['rho']:.6f} maxdiff={v['maxdiff']:.2e} dup={v['score_dup']}{flag}")
        except Exception as e:
            print(f"  ERR {bn}: {e}")
    print(f"\n{len(files)} file | {len(bad)} vi phạm")
    if bad and a.check:
        sys.exit(2)


if __name__ == "__main__":
    main()