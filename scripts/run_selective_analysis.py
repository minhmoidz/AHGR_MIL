#!/usr/bin/env python3
"""Compute selective prediction metrics directly from test predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

BASE = Path("results/candidate_e/confirmatory")
OUTPUT = Path("paper_candidate_e/figures/selective_analysis.json")
PREDECLARED_COVERAGES = [0.70, 0.80, 0.90, 0.95]


def compute_metrics(labels, prob_1):
    auroc = roc_auc_score(labels, prob_1)
    brier = brier_score_loss(labels, prob_1)
    nll = log_loss(labels, [[1 - p, p] for p in prob_1])
    return {"auroc": round(auroc, 4), "brier": round(brier, 4), "nll": round(nll, 4)}


def aurc(labels, probs, scores):
    order = np.argsort(-scores, kind="mergesort")
    errors = (np.round(probs.argmax(axis=1)) != labels).astype(float)
    ce = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    return float(ce.mean())


def risk_at_coverage(labels, probs, scores, coverage):
    order = np.argsort(-scores, kind="mergesort")
    n_keep = max(1, int(len(labels) * coverage))
    keep = order[:n_keep]
    errors = (np.round(probs[keep].argmax(axis=1)) != labels[keep]).astype(float)
    return float(errors.mean())


def main():
    results = {}
    for cohort, cohort_dir in [("ESCA", "esca_5fold"), ("Lung", "lung_5fold")]:
        for variant in ["CE", "LS"]:
            all_labels, all_probs = [], []
            for f in range(5):
                subdir = variant
                if cohort == "ESCA" and variant == "LS" and f == 4:
                    subdir = "LS_retry_v2"
                path = BASE / cohort_dir / f"fold{f}" / subdir / "test_predictions.csv"
                if not path.exists():
                    print(f"Missing: {path}")
                    continue
                df = pd.read_csv(path)
                prob_cols = [c for c in df.columns if c.startswith("prob_")]
                all_labels.append(df["label"].to_numpy())
                all_probs.append(df[prob_cols].to_numpy())

            if len(all_labels) != 5:
                continue

            labels = np.concatenate(all_labels)
            probs = np.concatenate(all_probs, axis=0)
            prob_1 = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]

            pooled = compute_metrics(labels, prob_1)

            scores = {
                "max_confidence": probs.max(axis=1),
                "entropy": -np.sum(probs * np.log(np.clip(probs, 1e-15, 1.0)), axis=1),
                "margin": np.sort(probs, axis=1)[:, -1] - np.sort(probs, axis=1)[:, -2],
            }

            sel_metrics = []
            for sel_name, score in scores.items():
                aurc_val = aurc(labels, probs, score)
                for cov in PREDECLARED_COVERAGES:
                    risk = risk_at_coverage(labels, probs, score, cov)
                    sel_metrics.append({
                        "selector": sel_name,
                        "coverage": cov,
                        "risk": round(risk, 4),
                        "aurc": round(aurc_val, 4),
                    })

            conf = probs.max(axis=1)
            wrong = (probs.argmax(axis=1) != labels).astype(int)
            hce = []
            for thresh in [0.90, 0.95]:
                over = conf >= thresh
                err_rate = float(wrong[over].mean()) if over.any() else 0.0
                hce.append({
                    "threshold": thresh,
                    "n_above": int(over.sum()),
                    "n_errors": int(wrong[over].sum()),
                    "error_rate": round(err_rate, 4),
                })

            results[f"{cohort}_{variant}"] = {
                "pooled_metrics": pooled,
                "selective_metrics": sel_metrics,
                "high_confidence_errors": hce,
            }
            print(f"{cohort} {variant}: AUROC={pooled['auroc']}, NLL={pooled['nll']}, Brier={pooled['brier']}")

    json.dump(results, open(OUTPUT, "w"), indent=2)
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
