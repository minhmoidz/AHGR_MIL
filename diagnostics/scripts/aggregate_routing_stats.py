import os
import sys
import glob
import numpy as np
import pandas as pd

def main():
    globs = sys.argv[1:] if len(sys.argv) > 1 else [
        "results/canonical/TCGA-Lung/hier_seed42_fold*/routing_stats_slide.csv"]
    paths = []
    for g in globs:
        paths += sorted(glob.glob(g))
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        print("no routing_stats_slide.csv found")
        sys.exit(1)

    slides = [pd.read_csv(p) for p in paths]
    all_slide = pd.concat(slides, ignore_index=True)
    os.makedirs("diagnostics/data", exist_ok=True)
    all_slide.to_csv("diagnostics/data/routing_stats.csv", index=False)

    rows = []
    for df in all_slide.groupby("fold"):
        fold, g = df
        all_H = np.repeat(g["H_mean"].to_numpy(), g["n_groups"].to_numpy())
        all_w = np.repeat(g["w_mean"].to_numpy(), g["n_groups"].to_numpy())
        rows.append({
            "fold": int(fold),
            "n_slides": len(g),
            "n_groups_total": int(g["n_groups"].sum()),
            "H_std_within_slide_median": float(g["H_std"].median()),
            "H_std_across_all_groups": float(np.std(all_H)),
            "w_std_within_slide_median": float(g["w_std"].median()),
            "w_std_across_all_groups": float(np.std(all_w)),
            "pct_groups_clamped": float(np.mean(g[["pct_clamped_low", "pct_clamped_high"]].max(axis=1) > 0) * 100.0),
            "w_ratio_max_min_median": float(g["w_ratio_max_min"].median()),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv("diagnostics/data/routing_stats_fold_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nWROTE diagnostics/data/routing_stats.csv ({len(all_slide)} slides)")
    print(f"WROTE diagnostics/data/routing_stats_fold_summary.csv")

if __name__ == '__main__':
    main()
