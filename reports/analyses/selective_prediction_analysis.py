#!/usr/bin/env python3
"""Selective prediction and calibration audit for existing WSI MIL prediction files.

This script is an analysis artifact only. It does not modify model code or result
outputs. It scans selected pre-GRACE and diagnostic prediction files, computes a
consistent metric suite, and writes TSV summaries for Q1 direction assessment.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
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
RESULTS = ROOT / "results"

OUT_INVENTORY = ROOT / "official_prediction_inventory.tsv"
OUT_SUMMARY = ROOT / "selective_prediction_summary.tsv"
OUT_RISK = ROOT / "risk_coverage_summary.tsv"
OUT_HCW = ROOT / "high_confidence_wrong_summary.tsv"
OUT_ABSTAIN = ROOT / "calibration_after_abstention.tsv"
OUT_AGG = ROOT / "selective_prediction_aggregate.tsv"

COVERAGES = [0.50, 0.70, 0.80, 0.90, 0.95, 1.00]
CONFIDENCE_SCORES = ["msp", "margin", "neg_entropy"]


@dataclass(frozen=True)
class RunItem:
    protocol: str
    dataset: str
    method: str
    fold: int | str
    path: Path


def iter_runs() -> Iterable[RunItem]:
    """Yield curated prediction files relevant to current Q1 decision."""
    datasets = ["TCGA-Lung", "TCGA-ESCA", "TCGA-ESCA-152"]
    baselines = ["GMMamba", "MambaMIL", "TransMIL", "DSMIL", "ACMIL", "IBMIL"]
    for method in baselines:
        for dataset in datasets:
            base = RESULTS / method / dataset
            if not base.exists():
                continue
            for fold_dir in sorted(base.glob("fold_*")):
                pred = fold_dir / "predictions.csv"
                if pred.exists():
                    fold = fold_dir.name.replace("fold_", "")
                    yield RunItem("Direct", dataset, method, int(fold), pred)

    # Main proposed pre-GRACE Ours variant.
    for dataset in datasets:
        base = RESULTS / "Ours-GMMamba" / dataset
        if not base.exists():
            continue
        for fold_dir in sorted(base.glob("fold_*")):
            pred = fold_dir / "v_temp2_cga_ls_cls" / "predictions.csv"
            if pred.exists():
                fold = fold_dir.name.replace("fold_", "")
                yield RunItem("Direct", dataset, "Ours-v_temp2_cga_ls_cls", int(fold), pred)

    # Ours ablations useful for mechanism/protocol context.
    ours_variants = ["v_temp2_cga_ls", "cga_cls_only", "er_cls_only", "ours_v1_temp2"]
    for dataset in ["TCGA-Lung", "TCGA-ESCA", "TCGA-ESCA-152"]:
        base = RESULTS / "Ours-GMMamba" / dataset
        if not base.exists():
            continue
        for fold_dir in sorted(base.glob("fold_*")):
            fold = fold_dir.name.replace("fold_", "")
            for variant in ours_variants:
                pred = fold_dir / variant / "predictions.csv"
                if pred.exists():
                    yield RunItem("Direct-ablation", dataset, f"Ours-{variant}", int(fold), pred)

    # P1 Lung failure-mode block.
    p1 = RESULTS / "p1_baselines" / "TCGA-Lung"
    if p1.exists():
        for method in ["baseline", "ier", "hier", "ahgr"]:
            for fold in range(5):
                d = p1 / (method if fold == 0 else f"{method}_fold{fold}")
                pred = d / "predictions.csv"
                if pred.exists():
                    yield RunItem("P1-Lung", "TCGA-Lung", f"P1-{method}", fold, pred)

    # P6 stress-test blocks.
    p6_lung = RESULTS / "p6_lung" / "TCGA-Lung"
    if p6_lung.exists():
        for fold in range(5):
            for prefix, method in [("baseline", "P6-Lung-baseline"), ("hier_p3_seed42", "P6-Lung-P3-seed42")]:
                pred = p6_lung / f"{prefix}_fold{fold}" / "predictions.csv"
                if pred.exists():
                    yield RunItem("P6-Lung", "TCGA-Lung", method, fold, pred)

    p6_rcc = RESULTS / "p6_rcc" / "TCGA-RCC"
    if p6_rcc.exists():
        for fold in range(5):
            for prefix, method in [("baseline", "P6-RCC-baseline"), ("p3_seed42", "P6-RCC-P3-seed42")]:
                pred = p6_rcc / f"{prefix}_fold{fold}" / "predictions.csv"
                if pred.exists():
                    yield RunItem("P6-RCC", "TCGA-RCC", method, fold, pred)

    # GRACE diagnostic evidence already known to be exploratory/negative.
    grace_items = [
        ("GRACE-diagnostic", "TCGA-Lung", "GRACE-learned-routing-f0", "fold0", RESULTS / "grace_m4_lung_fold0" / "primary_seed42_30ep_tmux1" / "predictions.csv"),
        ("GRACE-diagnostic", "TCGA-Lung", "GRACE-clean-no-routing-f0", "fold0", RESULTS / "grace_m4_lung_fold0" / "grace_reg_no_routing_seed42_30ep_tmux1" / "predictions.csv"),
        ("GRACE-diagnostic", "TCGA-Lung", "GRACE-uniform-rerun2-f0", "fold0", RESULTS / "grace_m4_lung_fold0" / "control_uniform_seed42_30ep_rerun2_current" / "predictions.csv"),
        ("GRACE-diagnostic", "TCGA-Lung", "GRACE-uniform-proxy-f1", "fold1", RESULTS / "grace_uniform_proxy" / "lung_fold1_seed42_30ep" / "predictions.csv"),
        ("GRACE-diagnostic", "TCGA-RCC", "GRACE-uniform-proxy-rcc-f0", "fold0", RESULTS / "grace_uniform_proxy" / "rcc_fold0_seed42_30ep" / "predictions.csv"),
    ]
    for protocol, dataset, method, fold, pred in grace_items:
        if pred.exists():
            yield RunItem(protocol, dataset, method, fold, pred)


def load_prediction(path: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, int]:
    df = pd.read_csv(path)
    if "split" in df.columns:
        test = df[df["split"].astype(str).str.lower() == "test"].copy()
        if not test.empty:
            df = test
    if "label" not in df.columns:
        raise ValueError("missing label column")
    y = df["label"].to_numpy(dtype=int)

    prob_cols = sorted([c for c in df.columns if c.startswith("prob_")], key=lambda x: int(x.split("_")[1]) if x.split("_")[1].isdigit() else 999)
    # Match the Day1.5 audit convention: for binary files, a `prob` column is
    # authoritative positive-class probability even if diagnostic `prob_0/1`
    # columns are also present. For multiclass files, use `prob_0..prob_C`.
    if "prob" in df.columns and (not prob_cols or len(set(y)) <= 2):
        p = df["prob"].to_numpy(dtype=float)
        probs = np.column_stack([1 - p, p])
    elif "probability" in df.columns and (not prob_cols or len(set(y)) <= 2):
        p = df["probability"].to_numpy(dtype=float)
        probs = np.column_stack([1 - p, p])
    elif prob_cols:
        probs = df[prob_cols].to_numpy(dtype=float)
        probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-15, None)
    else:
        raise ValueError("missing probability columns")

    n_classes = probs.shape[1]
    if "pred" in df.columns:
        pred = df["pred"].to_numpy(dtype=int)
    elif "prediction" in df.columns:
        pred = df["prediction"].to_numpy(dtype=int)
    else:
        pred = probs.argmax(axis=1)
    return df, y, pred, probs, n_classes


def ece(y: np.ndarray, pred: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    correct = pred == y
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y)
    out = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = ((conf >= lo) & (conf <= hi)) if i == 0 else ((conf > lo) & (conf <= hi))
        if mask.sum() == 0:
            continue
        out += (mask.sum() / total) * abs(correct[mask].mean() - conf[mask].mean())
    return float(out)


def brier_multi(y: np.ndarray, probs: np.ndarray) -> float:
    classes = list(range(probs.shape[1]))
    y_onehot = label_binarize(y, classes=classes)
    if probs.shape[1] == 2 and y_onehot.shape[1] == 1:
        y_onehot = np.column_stack([1 - y_onehot[:, 0], y_onehot[:, 0]])
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-15, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def confidence_scores(probs: np.ndarray) -> dict[str, np.ndarray]:
    sorted_probs = np.sort(probs, axis=1)
    msp = probs.max(axis=1)
    margin = sorted_probs[:, -1] - sorted_probs[:, -2] if probs.shape[1] > 1 else np.ones(len(probs))
    max_ent = math.log(probs.shape[1]) if probs.shape[1] > 1 else 1.0
    neg_entropy = 1.0 - entropy(probs) / max_ent
    return {"msp": msp, "margin": margin, "neg_entropy": neg_entropy}


def base_metrics(y: np.ndarray, pred: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    n_classes = probs.shape[1]
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "ece10": ece(y, pred, probs, 10),
        "brier": brier_multi(y, probs),
        "nll": float(log_loss(y, np.clip(probs, 1e-15, 1.0), labels=list(range(n_classes)))),
    }
    if n_classes == 2:
        positive = probs[:, 1]
        out["auroc"] = float(roc_auc_score(y, positive)) if len(np.unique(y)) > 1 else float("nan")
        out["auprc"] = float(average_precision_score(y, positive)) if len(np.unique(y)) > 1 else float("nan")
        out["binary_f1"] = float(f1_score(y, pred, zero_division=0))
    else:
        ybin = label_binarize(y, classes=list(range(n_classes)))
        out["auroc"] = float(roc_auc_score(ybin, probs, average="macro", multi_class="ovr"))
        out["auprc"] = float(average_precision_score(ybin, probs, average="macro"))
        out["binary_f1"] = float("nan")
    return out


def retained_indices(conf: np.ndarray, coverage: float) -> np.ndarray:
    n = len(conf)
    k = max(1, int(math.ceil(n * coverage)))
    return np.argsort(-conf)[:k]


def risk_coverage_metrics(y: np.ndarray, pred: np.ndarray, probs: np.ndarray, score_name: str, conf: np.ndarray) -> dict[str, float]:
    order = np.argsort(-conf)
    correct = (pred == y)[order]
    risks = 1.0 - np.cumsum(correct) / np.arange(1, len(y) + 1)
    aurc = float(risks.mean())
    best_possible = np.sort(pred != y)
    optimal_risks = np.cumsum(best_possible) / np.arange(1, len(y) + 1)
    eaurc = float(aurc - optimal_risks.mean())
    out = {"aurc": aurc, "eaurc": eaurc}
    for cov in COVERAGES:
        idx = retained_indices(conf, cov)
        y_r, p_r, probs_r = y[idx], pred[idx], probs[idx]
        out[f"risk_at_{int(cov*100)}"] = float(1.0 - accuracy_score(y_r, p_r))
        out[f"accuracy_at_{int(cov*100)}"] = float(accuracy_score(y_r, p_r))
        out[f"ece10_at_{int(cov*100)}"] = ece(y_r, p_r, probs_r, 10)
        out[f"nll_at_{int(cov*100)}"] = float(log_loss(y_r, np.clip(probs_r, 1e-15, 1.0), labels=list(range(probs.shape[1])))) if len(set(y_r)) > 1 or probs.shape[1] > 2 else float("nan")
    return out


def high_conf_wrong(y: np.ndarray, pred: np.ndarray, probs: np.ndarray, conf: np.ndarray) -> dict[str, float]:
    wrong = pred != y
    out: dict[str, float] = {}
    for thr in [0.80, 0.90, 0.95, 0.99]:
        mask = conf >= thr
        out[f"n_ge_{thr:.2f}"] = int(mask.sum())
        out[f"wrong_ge_{thr:.2f}"] = int((wrong & mask).sum())
        out[f"wrong_rate_ge_{thr:.2f}"] = float((wrong & mask).sum() / mask.sum()) if mask.sum() else float("nan")
    out["mean_conf_wrong"] = float(conf[wrong].mean()) if wrong.sum() else float("nan")
    out["mean_conf_correct"] = float(conf[~wrong].mean()) if (~wrong).sum() else float("nan")
    return out


def fmt(v):
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.10g}"
    return str(v)


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    for row in rows:
        for k in row.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(row.get(k, "")) for k in keys})


def aggregate(summary_rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in summary_rows:
        if r.get("status") != "OK":
            continue
        groups.setdefault((r["protocol"], r["dataset"], r["method"]), []).append(r)
    rows = []
    metrics = ["accuracy", "auroc", "auprc", "macro_f1", "ece10", "brier", "nll", "msp_aurc", "msp_eaurc", "msp_risk_at_90", "msp_risk_at_95", "msp_wrong_rate_ge_0.90", "margin_aurc", "neg_entropy_aurc"]
    for (protocol, dataset, method), rs in sorted(groups.items()):
        out = {"protocol": protocol, "dataset": dataset, "method": method, "n_folds": len(rs), "folds": ",".join(map(str, sorted([r["fold"] for r in rs], key=str)))}
        for m in metrics:
            vals = np.array([float(r[m]) for r in rs if m in r and not math.isnan(float(r[m]))], dtype=float)
            out[f"{m}_mean"] = float(vals.mean()) if len(vals) else float("nan")
            out[f"{m}_std_pop"] = float(vals.std(ddof=0)) if len(vals) else float("nan")
        rows.append(out)
    return rows


def main() -> None:
    inventory_rows: list[dict] = []
    summary_rows: list[dict] = []
    risk_rows: list[dict] = []
    hcw_rows: list[dict] = []
    abstain_rows: list[dict] = []

    seen = set()
    for item in iter_runs():
        if item.path in seen:
            continue
        seen.add(item.path)
        rel = item.path.relative_to(ROOT)
        base = {"protocol": item.protocol, "dataset": item.dataset, "method": item.method, "fold": item.fold, "path": str(rel)}
        try:
            df, y, pred, probs, n_classes = load_prediction(item.path)
            inv = {**base, "status": "OK", "n_rows": len(df), "n_classes": n_classes, "columns": ",".join(df.columns)}
            inventory_rows.append(inv)
            bm = base_metrics(y, pred, probs)
            scores = confidence_scores(probs)
            summary = {**base, "status": "OK", "n_rows": len(df), "n_classes": n_classes, **bm}
            for score_name, conf in scores.items():
                rc = risk_coverage_metrics(y, pred, probs, score_name, conf)
                hcw = high_conf_wrong(y, pred, probs, conf)
                summary[f"{score_name}_aurc"] = rc["aurc"]
                summary[f"{score_name}_eaurc"] = rc["eaurc"]
                summary[f"{score_name}_risk_at_90"] = rc["risk_at_90"]
                summary[f"{score_name}_risk_at_95"] = rc["risk_at_95"]
                summary[f"{score_name}_wrong_rate_ge_0.90"] = hcw["wrong_rate_ge_0.90"]
                risk_rows.append({**base, "score": score_name, **rc})
                hcw_rows.append({**base, "score": score_name, **hcw})
                for cov in COVERAGES:
                    idx = retained_indices(conf, cov)
                    y_r, p_r, probs_r = y[idx], pred[idx], probs[idx]
                    abstain_rows.append({
                        **base,
                        "score": score_name,
                        "coverage": cov,
                        "n_retained": len(idx),
                        "accuracy": float(accuracy_score(y_r, p_r)),
                        "macro_f1": float(f1_score(y_r, p_r, average="macro", zero_division=0)),
                        "ece10": ece(y_r, p_r, probs_r, 10),
                        "brier": brier_multi(y_r, probs_r),
                        "nll": float(log_loss(y_r, np.clip(probs_r, 1e-15, 1.0), labels=list(range(n_classes)))),
                    })
            summary_rows.append(summary)
        except Exception as exc:
            inventory_rows.append({**base, "status": "ERROR", "error": str(exc)})
            summary_rows.append({**base, "status": "ERROR", "error": str(exc)})

    write_tsv(OUT_INVENTORY, inventory_rows)
    write_tsv(OUT_SUMMARY, summary_rows)
    write_tsv(OUT_RISK, risk_rows)
    write_tsv(OUT_HCW, hcw_rows)
    write_tsv(OUT_ABSTAIN, abstain_rows)
    write_tsv(OUT_AGG, aggregate(summary_rows))
    print(f"inventory_rows={len(inventory_rows)}")
    print(f"summary_rows={len(summary_rows)}")
    print(f"risk_rows={len(risk_rows)}")
    print(f"outputs={[str(p.relative_to(ROOT)) for p in [OUT_INVENTORY, OUT_SUMMARY, OUT_RISK, OUT_HCW, OUT_ABSTAIN, OUT_AGG]]}")


if __name__ == "__main__":
    main()
