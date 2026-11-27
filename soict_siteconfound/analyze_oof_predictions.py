"""Create joined OOF data and legacy descriptive seen/unseen summaries.

All paper inference is performed by ``analyze_oof_clustered.py``. In particular,
this module deliberately performs no slide-level hypothesis tests.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def bootstrap_difference(frame, value, group, reps, rng):
    """Patient-cluster bootstrap: mean(seen)-mean(unseen)."""
    # Collapse once, then resample cluster sufficient statistics.  This is
    # equivalent to concatenating all slides for every sampled patient, but
    # avoids thousands of repeated DataFrame filters/concatenations.
    clusters = (
        frame.groupby("patient_id", sort=False)
        .agg(value_sum=(value, "sum"), value_count=(value, "size"),
             in_group=(group, "first"), group_consistent=(group, "nunique"))
    )
    if not clusters.group_consistent.eq(1).all():
        raise ValueError(f"{group} must be constant within each patient")
    sums = clusters.value_sum.to_numpy(dtype=float)
    counts = clusters.value_count.to_numpy(dtype=float)
    in_group = clusters.in_group.to_numpy(dtype=bool)
    n_patients = len(clusters)
    draws = []
    for _ in range(reps):
        sampled = rng.integers(0, n_patients, size=n_patients)
        sampled_group = in_group[sampled]
        if sampled_group.any() and (~sampled_group).any():
            a_idx, b_idx = sampled[sampled_group], sampled[~sampled_group]
            a_mean = sums[a_idx].sum() / counts[a_idx].sum()
            b_mean = sums[b_idx].sum() / counts[b_idx].sum()
            draws.append(float(a_mean - b_mean))
    if not draws:
        raise ValueError(f"bootstrap requires both {group} groups")
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def load_method(pattern, split_root):
    paths = sorted(glob.glob(pattern))
    if len(paths) != 5:
        raise ValueError(f"expected five prediction files, got {len(paths)}: {pattern}")
    rows = []
    for path in paths:
        pred = pd.read_csv(path)
        fold = int(pred["fold"].iloc[0]) if "fold" in pred else int(
            path.rsplit("fold", 1)[1].split("/", 1)[0]
        )
        split = pd.read_csv(os.path.join(split_root, f"fold_{fold}.csv"))
        train_tss = set(
            split.loc[split.split == "train", "patient_id"].str.split("-").str[1]
        )
        meta = split[["slide_id", "patient_id", "label"]].copy()
        meta["tss"] = meta.patient_id.str.split("-").str[1]
        meta["tss_train_support"] = meta.tss.map(
            split.loc[split.split == "train", "patient_id"]
            .str.split("-").str[1].value_counts()
        ).fillna(0).astype(int)
        pred = pred.merge(meta, on="slide_id", suffixes=("", "_registry"),
                          validate="one_to_one")
        pred["label"] = pred.label_registry.astype(int)
        pred["seen_tss"] = pred.tss.isin(train_tss)
        pred["confidence"] = np.maximum(pred.prob, 1.0 - pred.prob)
        pred["correct"] = ((pred.prob >= 0.5).astype(int) == pred.label).astype(float)
        pred["fold"] = fold
        rows.append(pred)
    return pd.concat(rows, ignore_index=True)


def summarize(method, frame, reps, rng):
    rows = []
    for fold, part in [("pooled", frame)] + list(frame.groupby("fold")):
        for seen, group in part.groupby("seen_tss"):
            rows.append({
                "method": method, "fold": fold, "seen_tss": bool(seen),
                "n_slides": int(len(group)),
                "n_patients": int(group.patient_id.nunique()),
                "accuracy": float(group.correct.mean()),
                "mean_confidence": float(group.confidence.mean()),
                "mean_train_tss_support": float(group.tss_train_support.mean()),
            })
    seen, unseen = frame[frame.seen_tss], frame[~frame.seen_tss]
    tests = {}
    for value in ("correct", "confidence"):
        tests[value] = {
            "seen_mean": float(seen[value].mean()),
            "unseen_mean": float(unseen[value].mean()),
            "difference": float(seen[value].mean() - unseen[value].mean()),
            "patient_bootstrap_ci95": bootstrap_difference(
                frame, value, "seen_tss", reps, rng
            ),
        }
    return rows, tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="results/canonical/TCGA-Lung")
    ap.add_argument("--split-root", default="splits/canonical/TCGA-Lung")
    ap.add_argument("--out-dir", default="soict_siteconfound/results")
    ap.add_argument("--bootstrap-reps", type=int, default=2000)
    args = ap.parse_args()
    methods = {
        "hier": "hier_seed42_fold*/predictions.csv",
        "ier": "ier_seed42_fold*/predictions.csv",
    }
    rng = np.random.default_rng(20260902)
    all_rows, report = [], {}
    os.makedirs(args.out_dir, exist_ok=True)
    for method, suffix in methods.items():
        frame = load_method(os.path.join(args.results_root, suffix), args.split_root)
        rows, tests = summarize(method, frame, args.bootstrap_reps, rng)
        all_rows.extend(rows)
        report[method] = tests
        frame.to_csv(os.path.join(args.out_dir, f"{method}_oof_site_join.csv"), index=False)
    pd.DataFrame(all_rows).to_csv(
        os.path.join(args.out_dir, "oof_seen_unseen_summary.csv"), index=False
    )
    with open(os.path.join(args.out_dir, "oof_site_effects.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
