#!/usr/bin/env python3
"""
monitor_cggr_fold.py — Early-warning monitor for the CGGR fold-0 Phase B v1 run.

Reads the running run_v1 train metrics and compares the val_auc trajectory
against the AHGR baseline fold-0 reference. Prints a verdict every call so we
can abort/pivot EARLY instead of spending ~15h on an unfavorable direction.

Decision rule (Stage 12/13 adaptive loop):
  - At epoch E, compute running-best val_auc of CGGR v1 so far.
  - Compare to AHGR baseline's running-best val_auc at the SAME epoch count
    (from the canonical fold-0 train.log).
  - If CGGR running-best < AHGR running-best by >= DELTA for >= CHECK_EPOCHS
    consecutive checks after epoch >= GATE_START -> verdict FAILING (abort/pivot).
  - Else -> TRACKING (keep running).

Usage: python3 monitor_cggr_fold.py
"""
import csv
import glob
import os
import sys

RUN_DIR = "/mnt/data/minhtt/Gmmamba_ours/results/cggr/cggr_fold0/run_v1"
BASELINE_LOG = "/mnt/data/minhtt/Gmmamba_ours/results/canonical/TCGA-Lung/hier_seed42_fold0/train.log"
GATE_START = 15     # model-selection gate in run_ours (val gate >= 15)
CHECK_EPOCHS = 4    # consecutive failing checks before verdict
DELTA = 0.02        # running-best must lag baseline by >= 2pp to be FAILING


def load_baseline():
    """AHGR baseline fold-0: {epoch: val_auc} from train.log + running best."""
    base = {}
    if not os.path.exists(BASELINE_LOG):
        return base, {}
    for line in open(BASELINE_LOG):
        line = line.strip()
        if not line.startswith("[Epoch"):
            continue
        parts = [p for p in line.replace("[Epoch", "").replace("]", "").split()]
        # format: 000/100 val_acc=... val_auc=... val_f1=...
        ep = int(parts[0].split("/")[0])
        for tok in parts[1:]:
            if tok.startswith("val_auc="):
                base[ep] = float(tok.split("=")[1])
    # running best
    rb, best = {}, -1.0
    for ep in sorted(base):
        best = max(best, base[ep])
        rb[ep] = best
    return base, rb


def load_cggr():
    """CGGR run_v1: {epoch: val_auc} from metrics_*.csv + running best."""
    cggr = {}
    for fn in glob.glob(os.path.join(RUN_DIR, "metrics_*.csv")):
        with open(fn) as f:
            for row in csv.DictReader(f):
                if row.get("type") == "valid":
                    cggr[int(row["epoch"])] = float(row["auc"])
    rb, best = {}, -1.0
    for ep in sorted(cggr):
        best = max(best, cggr[ep])
        rb[ep] = best
    return cggr, rb


def main():
    base, base_rb = load_baseline()
    cggr, cggr_rb = load_cggr()
    if not cggr:
        print("NO_METRICS_YET: CGGR run has no val metrics yet")
        return 0

    last_ep = max(cggr.keys())
    # running best values at comparable epoch (or latest available)
    base_best_at = base_rb.get(last_ep, max(base_rb.values()) if base_rb else -1.0)
    cggr_best = cggr_rb[last_ep]
    gap = base_best_at - cggr_best

    print(f"epoch={last_ep}  CGGR_val_best_so_far={cggr_best:.4f}  "
          f"AHGR_val_best_at_{last_ep}={base_best_at:.4f}  gap(AHGR-CGGR)={gap:.4f}")

    if last_ep < GATE_START:
        print("EARLY: before selection gate; keep running")
        return 0

    # count recent consecutive failing checks
    fails = 0
    for ep in sorted(cggr.keys()):
        if ep < GATE_START:
            continue
        b = base_rb.get(ep, max(base_rb.values()) if base_rb else -1.0)
        if b - cggr_rb[ep] >= DELTA:
            fails += 1
    if fails >= CHECK_EPOCHS:
        print(f"FAILING: CGGR running-best lags AHGR by >= {DELTA} in {fails} "
              "of the last checked epochs. RECOMMEND: abort Phase B v1, "
              "investigate, pivot (diagnosis-paper framing).")
        return 1
    if gap >= DELTA:
        print(f"WARNING: current gap {gap:.4f} >= {DELTA} but not yet "
              f"{CHECK_EPOCHS} consecutive — keep running, re-check soon.")
        return 0
    print("TRACKING: CGGR within DELTA of baseline trajectory — keep running.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
