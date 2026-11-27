"""
Standardized evaluator for WSI classification benchmarks (canonical protocol).

Primary metric is PATIENT-LEVEL (CANONICAL README Rule 3): predictions of
slides sharing a patient are aggregated (mean of slide probs) and AUC /
Acc / F1 are computed at patient level. Slide-level metrics are secondary.

Schema is flexible across baselines:
  * standard  : slide_id, label, prob, pred, fold, split
  * DSMIL      : slide_id, label, probability, prediction
Patient id is recovered from --split_csv (slide_id -> patient_id) so that
baselines which do not write patient_id still get patient-level metrics.

Usage:
    python common_evaluator.py \
        --pred_csv   <run>/predictions.csv \
        --split_csv  splits/canonical/TCGA-Lung/fold_N.csv \
        --output_json <run>/metrics.json \
        --split test
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score


def compute_metrics(labels, probs, threshold=0.5, prefix=""):
    labels = np.asarray(labels, dtype=int)
    probs = np.asarray(probs, dtype=float)
    if not np.isfinite(probs).all():
        raise ValueError("Probabilities contain NaN or infinity")
    if ((probs < 0.0) | (probs > 1.0)).any():
        raise ValueError("Binary probabilities must lie in [0, 1]")
    preds = (probs >= threshold).astype(int)

    n_classes = len(np.unique(labels))
    auc = roc_auc_score(labels, probs) if n_classes >= 2 else float("nan")
    eps = np.finfo(np.float64).eps
    clipped = np.clip(probs, eps, 1.0 - eps)
    out = {
        "accuracy": round(float(accuracy_score(labels, preds)), 6),
        "auc": round(float(auc), 6),
        "f1": round(float(f1_score(labels, preds, zero_division=0)), 6),
        "brier": round(float(np.mean((probs - labels) ** 2)), 6),
        "nll": round(float(-np.mean(
            labels * np.log(clipped) + (1 - labels) * np.log(1.0 - clipped)
        )), 6),
    }
    return {f"{prefix}{k}": v for k, v in out.items()}


def patient_to_slide_map(split_csv):
    df = pd.read_csv(split_csv)
    if "patient_id" not in df.columns:
        return {}
    return {str(sid): str(pid) for sid, pid in zip(df["slide_id"], df["patient_id"])}


def evaluate_predictions_csv(pred_csv, split_csv, output_json=None,
                             split="test", agg="mean", threshold=0.5):
    df = pd.read_csv(pred_csv)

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

    metrics = compute_metrics(df["label"].values, df["prob"].values,
                              threshold=threshold, prefix="slide_")

    pmap = patient_to_slide_map(split_csv) if (split_csv and os.path.exists(split_csv)) else {}
    has_patient = bool(pmap) and df["slide_id"].astype(str).isin(pmap.keys()).any()
    if has_patient:
        g = df.copy()
        g["patient_id"] = g["slide_id"].astype(str).map(pmap)
        by = "max" if agg == "max" else "mean"
        aggdf = g.groupby("patient_id").agg(
            plabel=("label", "mean"), prob=("prob", by))
        aggdf = aggdf[aggdf["plabel"].isin([0.0, 1.0])]
        metrics.update(compute_metrics(aggdf["plabel"].values, aggdf["prob"].values,
                                       threshold=threshold, prefix="patient_"))
        metrics["patient_n"] = int(len(aggdf))
    else:
        metrics["patient_n"] = 0

    print(f"[Metrics] split={split}  patient_AUC={metrics.get('patient_auc','n/a')} "
          f"(n={metrics.get('patient_n',0)})  slide_AUC={metrics['slide_auc']:.4f}")

    if output_json:
        os.makedirs(os.path.dirname(output_json) or ".", exist_ok=True)
        with open(output_json, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"[Saved] {output_json}")

    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_csv", required=True)
    ap.add_argument("--split_csv", default=None,
                    help="Split CSV used to map slide_id -> patient_id")
    ap.add_argument("--output_json", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--agg", default="mean", choices=["mean", "max"])
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    evaluate_predictions_csv(
        a.pred_csv, a.split_csv, output_json=a.output_json,
        split=a.split, agg=a.agg, threshold=a.threshold)


if __name__ == "__main__":
    main()
