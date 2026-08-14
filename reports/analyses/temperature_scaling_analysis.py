#!/usr/bin/env python3
"""Cross-fold temperature-scaling diagnostics for existing prediction files.

Important limitation: current `predictions.csv` files generally contain test rows
only, not validation predictions. This script therefore does NOT implement the
ideal validation-only per-fold temperature scaling protocol. Instead, it fits a
single temperature for each (protocol, dataset, method) using out-of-target-fold
prediction rows and evaluates on the held-out fold. Treat outputs as diagnostic
for Q1 direction assessment, not final paper evidence.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

ROOT = Path("/home/minhtt/Gmmamba_ours")
SUMMARY = ROOT / "selective_prediction_summary.tsv"
OUT = ROOT / "temperature_scaling_summary.tsv"
REPORT = ROOT / "temperature_scaling_report.md"

CORE_METHODS = {
    "GMMamba",
    "Ours-v_temp2_cga_ls_cls",
    "MambaMIL",
    "TransMIL",
    "DSMIL",
    "ACMIL",
    "IBMIL",
}
CORE_DATASETS = {"TCGA-Lung", "TCGA-ESCA", "TCGA-ESCA-152"}


@dataclass
class PredPack:
    y: np.ndarray
    pred: np.ndarray
    probs: np.ndarray


def load_pred(path: Path) -> PredPack:
    df = pd.read_csv(path)
    if "split" in df.columns:
        test = df[df["split"].astype(str).str.lower() == "test"].copy()
        if not test.empty:
            df = test
    y = df["label"].to_numpy(dtype=int)
    prob_cols = sorted([c for c in df.columns if c.startswith("prob_")], key=lambda x: int(x.split("_")[1]) if x.split("_")[1].isdigit() else 999)
    if "prob" in df.columns and (not prob_cols or len(set(y)) <= 2):
        p = df["prob"].to_numpy(float)
        probs = np.column_stack([1 - p, p])
    elif "probability" in df.columns and (not prob_cols or len(set(y)) <= 2):
        p = df["probability"].to_numpy(float)
        probs = np.column_stack([1 - p, p])
    elif prob_cols:
        probs = df[prob_cols].to_numpy(float)
        probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-15, None)
    else:
        raise ValueError(f"missing probabilities in {path}")
    if "pred" in df.columns:
        pred = df["pred"].to_numpy(dtype=int)
    elif "prediction" in df.columns:
        pred = df["prediction"].to_numpy(dtype=int)
    else:
        pred = probs.argmax(axis=1)
    return PredPack(y=y, pred=pred, probs=probs)


def ece(y: np.ndarray, pred: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    correct = pred == y
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y)
    out = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = ((conf >= lo) & (conf <= hi)) if i == 0 else ((conf > lo) & (conf <= hi))
        if mask.sum():
            out += (mask.sum() / total) * abs(correct[mask].mean() - conf[mask].mean())
    return float(out)


def brier_multi(y: np.ndarray, probs: np.ndarray) -> float:
    y_one = label_binarize(y, classes=list(range(probs.shape[1])))
    if probs.shape[1] == 2 and y_one.shape[1] == 1:
        y_one = np.column_stack([1 - y_one[:, 0], y_one[:, 0]])
    return float(np.mean(np.sum((probs - y_one) ** 2, axis=1)))


def metrics(y: np.ndarray, pred: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "ece10": ece(y, pred, probs),
        "brier": brier_multi(y, probs),
        "nll": float(log_loss(y, np.clip(probs, 1e-15, 1.0), labels=list(range(probs.shape[1])))),
    }
    if probs.shape[1] == 2:
        out["auroc"] = float(roc_auc_score(y, probs[:, 1])) if len(np.unique(y)) > 1 else float("nan")
        out["auprc"] = float(average_precision_score(y, probs[:, 1])) if len(np.unique(y)) > 1 else float("nan")
    else:
        y_bin = label_binarize(y, classes=list(range(probs.shape[1])))
        out["auroc"] = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
        out["auprc"] = float(average_precision_score(y_bin, probs, average="macro"))
    return out


def temp_scale(probs: np.ndarray, t: float) -> np.ndarray:
    p = np.clip(probs, 1e-15, 1.0)
    logits = np.log(p)
    z = logits / max(t, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    expz = np.exp(z)
    return expz / expz.sum(axis=1, keepdims=True)


def fit_temperature(y: np.ndarray, probs: np.ndarray) -> float:
    labels = list(range(probs.shape[1]))

    def objective(log_t: float) -> float:
        t = math.exp(log_t)
        scaled = temp_scale(probs, t)
        return float(log_loss(y, np.clip(scaled, 1e-15, 1.0), labels=labels))

    res = minimize_scalar(objective, bounds=(math.log(0.05), math.log(20.0)), method="bounded", options={"xatol": 1e-4})
    return float(math.exp(res.x))


def fmt(v):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.10g}"
    return str(v)


def write_tsv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: fmt(r.get(k, "")) for k in keys})


def main() -> None:
    if not SUMMARY.exists():
        raise SystemExit("selective_prediction_summary.tsv missing; run selective_prediction_analysis.py first")
    s = pd.read_csv(SUMMARY, sep="\t")
    s = s[(s["protocol"] == "Direct") & (s["dataset"].isin(CORE_DATASETS)) & (s["method"].isin(CORE_METHODS)) & (s["status"] == "OK")]

    packs: dict[tuple[str, str, str, str], PredPack] = {}
    for _, row in s.iterrows():
        key = (row["protocol"], row["dataset"], row["method"], str(row["fold"]))
        packs[key] = load_pred(ROOT / row["path"])

    by_group: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for protocol, dataset, method, fold in packs:
        by_group[(protocol, dataset, method)].append(fold)

    rows: list[dict] = []
    for (protocol, dataset, method), folds in sorted(by_group.items()):
        if len(folds) < 2:
            continue
        folds = sorted(folds, key=lambda x: int(x) if x.isdigit() else x)
        for fold in folds:
            target = packs[(protocol, dataset, method, fold)]
            cal_folds = [f for f in folds if f != fold]
            y_cal = np.concatenate([packs[(protocol, dataset, method, f)].y for f in cal_folds])
            probs_cal = np.concatenate([packs[(protocol, dataset, method, f)].probs for f in cal_folds], axis=0)
            t = fit_temperature(y_cal, probs_cal)
            before = metrics(target.y, target.pred, target.probs)
            scaled = temp_scale(target.probs, t)
            # Temperature scaling preserves ranking but may change thresholded pred.
            pred_scaled = scaled.argmax(axis=1)
            after = metrics(target.y, pred_scaled, scaled)
            out = {
                "protocol": protocol,
                "dataset": dataset,
                "method": method,
                "fold": fold,
                "mode": "cross_fold_testrow_calibration_diagnostic",
                "temperature": t,
                "n_calibration_rows": len(y_cal),
                "n_eval_rows": len(target.y),
            }
            for k, v in before.items():
                out[f"before_{k}"] = v
            for k, v in after.items():
                out[f"after_{k}"] = v
                out[f"delta_{k}"] = v - before[k]
            rows.append(out)

    write_tsv(OUT, rows)

    df = pd.DataFrame(rows)
    agg_rows = []
    if not df.empty:
        metrics_names = ["accuracy", "auroc", "auprc", "macro_f1", "ece10", "brier", "nll"]
        for (dataset, method), g in df.groupby(["dataset", "method"]):
            r = {"dataset": dataset, "method": method, "n_folds": len(g), "temperature_mean": float(g["temperature"].mean())}
            for m in metrics_names:
                r[f"before_{m}_mean"] = float(g[f"before_{m}"].mean())
                r[f"after_{m}_mean"] = float(g[f"after_{m}"].mean())
                r[f"delta_{m}_mean"] = float(g[f"delta_{m}"].mean())
            agg_rows.append(r)
    agg = pd.DataFrame(agg_rows).sort_values(["dataset", "method"]) if agg_rows else pd.DataFrame()

    lines = [
        "# Temperature Scaling Diagnostic Report",
        "",
        "Date: 2026-07-20",
        "Status: diagnostic only; current prediction files contain test rows only, not validation predictions.",
        "",
        "## Important limitation",
        "",
        "The ideal protocol is validation-only temperature scaling within each fold. Current saved `predictions.csv` files generally contain only `split=test`, so this script uses a cross-fold diagnostic: fit one temperature using the other folds' prediction rows and evaluate on the held-out fold. Do not treat this as final paper evidence until validation predictions are exported or regenerated.",
        "",
        f"Rows written: `{OUT.name}` with {len(rows)} fold-level rows.",
        "",
        "## Aggregate diagnostic summary",
        "",
    ]
    if not agg.empty:
        keep = ["dataset", "method", "n_folds", "temperature_mean", "before_ece10_mean", "after_ece10_mean", "delta_ece10_mean", "before_nll_mean", "after_nll_mean", "delta_nll_mean", "before_brier_mean", "after_brier_mean", "delta_brier_mean", "before_auroc_mean", "after_auroc_mean", "before_auprc_mean", "after_auprc_mean"]
        lines.append("```tsv")
        lines.append(agg[keep].to_csv(sep="\t", index=False).strip())
        lines.append("```")
    lines.extend([
        "",
        "## Next requirement for paper claims",
        "",
        "Export or regenerate validation-set probabilities for each fold and rerun temperature scaling with validation-fitted temperatures before making any calibration claim.",
    ])
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"rows={len(rows)}")
    print(f"wrote={OUT.relative_to(ROOT)}")
    print(f"report={REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
