#!/usr/bin/env python3
"""Automated Post-Training Evaluation Pipeline for Candidate E Calibration Research.
Evaluates 10k Paired Bootstrap, TRC Non-Inferiority & Calibration Gates across ESCA & Lung cohorts.
"""

from __future__ import annotations
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from sklearn.utils import resample

ROOT = Path(__file__).resolve().parent.parent

def check_lung_ls_complete() -> bool:
    """Check if all 5 folds of Lung LS have completed."""
    for fold in range(5):
        pm_path = ROOT / f"results/candidate_e/confirmatory/lung_5fold/fold{fold}/LS/proxy_metrics.json"
        if not pm_path.exists():
            return False
    return True

def run_evaluation() -> dict:
    print("=" * 70)
    print("RUNNING AUTOMATED CANDIDATE E STATISTICAL EVALUATION PIPELINE")
    print("=" * 70)
    
    # 1. Load test predictions for ESCA & Lung (CE vs LS)
    ce_all, ls_all = [], []
    
    # ESCA Folds
    for fold in range(5):
        ce_p = ROOT / f"results/candidate_e/confirmatory/esca_5fold/fold{fold}/CE/test_predictions.csv"
        # Check fold 4 LS alternative path if needed
        ls_p = ROOT / f"results/candidate_e/confirmatory/esca_5fold/fold{fold}/LS/test_predictions.csv"
        if not ls_p.exists():
            ls_p = ROOT / f"results/candidate_e/confirmatory/esca_5fold/fold{fold}/LS_seed46_lr1e4/test_predictions.csv"
        
        if ce_p.exists() and ls_p.exists():
            ce_all.append(pd.read_csv(ce_p))
            ls_all.append(pd.read_csv(ls_p))
            
    # Lung Folds
    for fold in range(5):
        ce_p = ROOT / f"results/candidate_e/confirmatory/lung_5fold/fold{fold}/CE/test_predictions.csv"
        ls_p = ROOT / f"results/candidate_e/confirmatory/lung_5fold/fold{fold}/LS/test_predictions.csv"
        if ce_p.exists() and ls_p.exists():
            ce_all.append(pd.read_csv(ce_p))
            ls_all.append(pd.read_csv(ls_p))
            
    if not ce_all or not ls_all:
        print("ERROR: Test predictions missing for pooled evaluation.")
        return {"status": "FAILED", "reason": "Missing test predictions"}
        
    ce_df = pd.concat(ce_all, ignore_index=True)
    ls_df = pd.concat(ls_all, ignore_index=True)
    
    n_samples = len(ce_df)
    print(f"Pooled samples: {n_samples} CE vs {len(ls_df)} LS predictions.")
    
    # 2. Compute point metrics
    y_ce, p_ce = ce_df["label"].values, ce_df["prob_1"].values
    y_ls, p_ls = ls_df["label"].values, ls_df["prob_1"].values
    
    metrics = {
        "CE": {
            "auroc": float(roc_auc_score(y_ce, p_ce)),
            "auprc": float(average_precision_score(y_ce, p_ce)),
            "nll": float(log_loss(y_ce, p_ce)),
            "brier": float(brier_score_loss(y_ce, p_ce))
        },
        "LS": {
            "auroc": float(roc_auc_score(y_ls, p_ls)),
            "auprc": float(average_precision_score(y_ls, p_ls)),
            "nll": float(log_loss(y_ls, p_ls)),
            "brier": float(brier_score_loss(y_ls, p_ls))
        }
    }
    
    # 3. Paired Bootstrap 10,000 Iterations
    print("Running 10,000 Paired Bootstrap iterations...")
    n_iter = 10000
    np.random.seed(42)
    diffs = {"auroc": [], "auprc": [], "nll": [], "brier": []}
    
    for i in range(n_iter):
        idx = resample(np.arange(n_samples), replace=True)
        c_b, l_b = ce_df.iloc[idx], ls_df.iloc[idx]
        
        y_c, p_c = c_b["label"].values, c_b["prob_1"].values
        y_l, p_l = l_b["label"].values, l_b["prob_1"].values
        
        diffs["auroc"].append(roc_auc_score(y_l, p_l) - roc_auc_score(y_c, p_c))
        diffs["auprc"].append(average_precision_score(y_l, p_l) - average_precision_score(y_c, p_c))
        diffs["nll"].append(log_loss(y_l, p_l) - log_loss(y_c, p_c))
        diffs["brier"].append(brier_score_loss(y_l, p_l) - brier_score_loss(y_c, p_c))
        
    bootstrap_results = {}
    all_gates_passed = True
    
    for key in ["auroc", "auprc", "nll", "brier"]:
        arr = np.array(diffs[key])
        mean_diff = float(np.mean(arr))
        ci_95 = [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
        
        # Gates definition:
        # AUROC: Non-inferiority gate (95% CI Lower Bound > -0.01)
        # NLL / Brier: Calibration improvement gate (95% CI Upper Bound < 0.0)
        if key in ["auroc", "auprc"]:
            pass_gate = ci_95[0] > -0.01
        else:
            pass_gate = ci_95[1] < 0.0
            
        if not pass_gate:
            all_gates_passed = False
            
        bootstrap_results[key] = {
            "mean_diff": mean_diff,
            "ci_95": ci_95,
            "pass_gate": pass_gate
        }
        print(f"[{key.upper()}] Diff Mean: {mean_diff:+.4f}, 95% CI: ({ci_95[0]:+.4f}, {ci_95[1]:+.4f}) -> Gate: {'PASS' if pass_gate else 'FAIL'}")
        
    final_payload = {
        "status": "PASSED" if all_gates_passed else "REJECTED",
        "all_gates_passed": all_gates_passed,
        "n_samples": n_samples,
        "metrics": metrics,
        "bootstrap": bootstrap_results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    }
    
    output_path = ROOT / "results/candidate_e/confirmatory/FINAL_EVALUATION_REPORT.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(final_payload, f, indent=2)
        
    print("=" * 70)
    print(f"FINAL EVALUATION COMPLETE: Status = {final_payload['status']}")
    print(f"Saved report to: {output_path}")
    print("=" * 70)
    return final_payload

if __name__ == "__main__":
    run_evaluation()
