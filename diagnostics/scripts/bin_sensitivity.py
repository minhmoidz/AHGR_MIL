import os
import sys
import glob
import re
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath('diagnostics'))
from mil_stats import brier_decomposition, expected_calibration_error

N_BINS = [10, 15, 20, 30, 50]
MODES = ["baseline", "ier", "hier"]


def parse_name(base):
    m = re.match(r"^(TCGA-\w+)_(.+)_(\d+)_fold\d+\.csv$", base)
    return m.group(1), m.group(2), int(m.group(3))


def load_pooled(pred_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(pred_dir, "*.csv"))):
        base = os.path.basename(f)
        ds, mode, seed = parse_name(base)
        if mode not in MODES:
            continue
        df = pd.read_csv(f)
        rows.append(df.assign(dataset=ds, mode=mode, seed=seed))
    return pd.concat(rows, ignore_index=True)


def main():
    pred_dirs = {
        "TCGA-Lung": "diagnostics/data/pred_ladder",
        "TCGA-ESCA": "diagnostics/data/pred_esca_v2",
    }
    recs = []
    for ds, pred_dir in pred_dirs.items():
        allp = load_pooled(pred_dir)
        for mode, g in allp.groupby("mode"):
            y = g["label"].values.astype(float)
            p = g["prob"].values.astype(float)
            for n_bins in N_BINS:
                bd = brier_decomposition(y, p, n_bins=n_bins, strategy="uniform")
                recs.append(dict(dataset=ds, mode=mode, n_bins=n_bins,
                                 reliability=bd["reliability"],
                                 resolution=bd["resolution"],
                                 uncertainty=bd["uncertainty"],
                                 residual=bd["residual"],
                                 ece=expected_calibration_error(y, p, n_bins=n_bins,
                                                                strategy="uniform")))
    df = pd.DataFrame(recs)
    os.makedirs("diagnostics/data", exist_ok=True)
    df.to_csv("diagnostics/data/brier_bin_sensitivity.csv", index=False)
    print(df.round(4).to_string(index=False))
    print("\nWROTE diagnostics/data/brier_bin_sensitivity.csv")


if __name__ == '__main__':
    main()
