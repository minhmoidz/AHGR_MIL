"""Cluster-aware, class-standardized audit of existing Lung OOF predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def adaptive_ece(label, probability, bins=10):
    prediction = probability >= 0.5
    correctness = prediction == label
    confidence = np.maximum(probability, 1 - probability)
    groups = pd.qcut(pd.Series(confidence), q=min(bins, len(confidence)),
                     duplicates="drop", labels=False)
    return float(sum(
        (groups == group).mean()
        * abs(correctness[groups == group].mean() - confidence[groups == group].mean())
        for group in np.unique(groups)
    ))


def load_patients(path):
    slides = pd.read_csv(path)
    required = {"fold", "patient_id", "tss", "seen_tss", "label", "prob"}
    if missing := required - set(slides):
        raise ValueError(f"{path}: missing {sorted(missing)}")
    consistency = slides.groupby("patient_id").agg(
        folds=("fold", "nunique"), labels=("label", "nunique"),
        sites=("tss", "nunique"), seen=("seen_tss", "nunique"),
    )
    if consistency.gt(1).any().any():
        raise ValueError(f"{path}: patient metadata changes across slides")
    patients = slides.groupby("patient_id", as_index=False).agg(
        fold=("fold", "first"), label=("label", "first"),
        tss=("tss", "first"), seen_tss=("seen_tss", "first"),
        probability=("prob", "mean"), n_slides=("slide_id", "size"),
    )
    patients["prediction"] = (patients.probability >= 0.5).astype(int)
    patients["correct"] = (patients.prediction == patients.label).astype(float)
    patients["confidence"] = np.maximum(patients.probability,
                                         1 - patients.probability)
    patients["brier"] = (patients.probability - patients.label) ** 2
    clipped = np.clip(patients.probability, 1e-12, 1 - 1e-12)
    patients["nll"] = -(patients.label * np.log(clipped)
                         + (1 - patients.label) * np.log(1 - clipped))
    return patients


def standardized_gap(frame, outcome):
    differences = []
    for (_, _), group in frame.groupby(["fold", "label"]):
        seen, unseen = group[group.seen_tss], group[~group.seen_tss]
        if len(seen) and len(unseen):
            differences.append(seen[outcome].mean() - unseen[outcome].mean())
    if not differences:
        raise ValueError("no fold/class stratum contains both site-familiarity groups")
    return float(np.mean(differences))


def stratified_patient_bootstrap(frame, outcome, reps, seed):
    rng = np.random.default_rng(seed)
    means = {}
    for key, group in frame.groupby(["fold", "label", "seen_tss"]):
        values = group[outcome].to_numpy(dtype=float)
        sampled = values[rng.integers(0, len(values), size=(reps, len(values)))]
        means[key] = sampled.mean(axis=1)
    differences = []
    for fold, label in sorted({(key[0], key[1]) for key in means}):
        if (fold, label, True) in means and (fold, label, False) in means:
            differences.append(
                means[(fold, label, True)] - means[(fold, label, False)]
            )
    draws = np.stack(differences).mean(axis=0)
    return {"estimate": standardized_gap(frame, outcome),
            "ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
            "reps": reps}


def site_permutation_test(frame, outcome, reps, seed):
    sites = frame.groupby(["fold", "label", "tss"], as_index=False).agg(
        seen_tss=("seen_tss", "first"), value=(outcome, "mean")
    )
    observed = standardized_gap(sites.rename(columns={"value": outcome}), outcome)
    rng = np.random.default_rng(seed); differences = []
    for _, group in sites.groupby(["fold", "label"]):
        values = group.value.to_numpy(dtype=float)
        n_seen = int(group.seen_tss.sum())
        if n_seen == 0 or n_seen == len(values):
            continue
        random_order = np.argsort(rng.random((reps, len(values))), axis=1)
        seen_idx = random_order[:, :n_seen]
        unseen_idx = random_order[:, n_seen:]
        differences.append(values[seen_idx].mean(axis=1)
                           - values[unseen_idx].mean(axis=1))
    null = np.stack(differences).mean(axis=0)
    return {"estimate": observed,
            "p_two_sided": float((1 + np.sum(np.abs(null) >= abs(observed))) /
                                  (1 + reps)),
            "reps": reps, "n_fold_site_units": int(len(sites))}


def summarize(method, frame, reps):
    strata = []
    for (fold, label, seen), group in frame.groupby(["fold", "label", "seen_tss"]):
        strata.append({
            "method": method, "fold": int(fold), "label": int(label),
            "seen_tss": bool(seen), "n_patients": int(len(group)),
            "accuracy": float(group.correct.mean()),
            "confidence": float(group.confidence.mean()),
            "brier": float(group.brier.mean()), "nll": float(group.nll.mean()),
        })
    inference = {}
    for offset, outcome in enumerate(("correct", "confidence", "brier", "nll")):
        inference[outcome] = {
            "patient_bootstrap": stratified_patient_bootstrap(
                frame, outcome, reps, 20260902 + offset
            ),
            "site_permutation": site_permutation_test(
                frame, outcome, reps, 20261002 + offset
            ),
        }
    calibration = {}
    for seen, group in frame.groupby("seen_tss"):
        calibration["seen" if seen else "unseen"] = {
            "n_patients": int(len(group)),
            "adaptive_ece": adaptive_ece(group.label.to_numpy(),
                                           group.probability.to_numpy()),
            "brier": float(group.brier.mean()), "nll": float(group.nll.mean()),
        }
    return strata, {"inference": inference, "calibration": calibration,
                    "patient_equal_weighting": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="soict_siteconfound/results")
    ap.add_argument("--reps", type=int, default=10000)
    args = ap.parse_args()
    root = Path(args.results); rows, report = [], {}
    for method in ("hier", "ier"):
        patients = load_patients(root / f"{method}_oof_site_join.csv")
        method_rows, method_report = summarize(method, patients, args.reps)
        rows.extend(method_rows); report[method] = method_report
        patients.to_csv(root / f"{method}_patient_oof.csv", index=False)
    pd.DataFrame(rows).to_csv(root / "oof_patient_standardized_strata.csv", index=False)
    with open(root / "oof_clustered_inference.json", "w") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
