"""
Standardized evaluator for WSI classification benchmarks.

Reads predictions.csv and computes Accuracy, AUC, F1 consistent with
GMMamba paper protocol (binary classification, threshold=0.5).

Usage:
    python common_evaluator.py \
        --pred_csv results/GMMamba/TCGA-ESCA/fold_0/predictions.csv \
        --output_json results/GMMamba/TCGA-ESCA/fold_0/metrics.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    f1_score,
)


def compute_metrics(labels, probs, threshold=0.5):
    """
    labels : array of int (0 or 1)
    probs  : array of float (probability of positive class = class 1)
    Returns dict with accuracy, auc, f1.
    """
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, zero_division=0)

    n_classes = len(np.unique(labels))
    if n_classes < 2:
        auc = float("nan")
    else:
        auc = roc_auc_score(labels, probs)

    return {"accuracy": round(acc, 6), "auc": round(auc, 6), "f1": round(f1, 6)}


def evaluate_predictions_csv(pred_csv, output_json=None, split="test"):
    """Load predictions.csv and compute metrics for the test split."""
    df = pd.read_csv(pred_csv)

    # Intelligent column mapping fallbacks for DSMIL and other baselines
    if "probability" in df.columns and "prob" not in df.columns:
        df["prob"] = df["probability"]
    if "prediction" in df.columns and "pred" not in df.columns:
        df["pred"] = df["prediction"]

    required = {"slide_id", "label", "prob"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"predictions.csv missing columns: {missing}")

    if "split" in df.columns:
        df = df[df["split"] == split]

    if df.empty:
        raise ValueError(f"No rows with split='{split}' in {pred_csv}")

    metrics = compute_metrics(df["label"].values, df["prob"].values)
    print(f"[Metrics] split={split}  Acc={metrics['accuracy']:.4f}  "
          f"AUC={metrics['auc']:.4f}  F1={metrics['f1']:.4f}")

    if output_json:
        os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
        with open(output_json, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"[Saved] {output_json}")

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_csv", required=True,
                        help="Path to predictions.csv")
    parser.add_argument("--output_json", default=None,
                        help="Where to save metrics.json")
    parser.add_argument("--split", default="test",
                        help="Which split to evaluate (default: test)")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    evaluate_predictions_csv(
        args.pred_csv,
        output_json=args.output_json,
        split=args.split,
    )


if __name__ == "__main__":
    main()
