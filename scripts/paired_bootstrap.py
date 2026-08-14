#!/usr/bin/env python3
"""Paired Bootstrap 10k for Confirmatory Gate Evaluation (TRC §13).

Computes 95% confidence intervals for AUROC and AUPRC differences
using patient-level paired bootstrap resampling.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import label_binarize


def load_predictions(pred_path: Path) -> pd.DataFrame:
    """Load test predictions CSV."""
    return pd.read_csv(pred_path)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Compute AUROC, AUPRC, NLL, Brier for binary classification."""
    n_classes = probs.shape[1]
    preds = probs.argmax(axis=1)
    
    # Clip for numerical stability
    probs_clipped = np.clip(probs, 1e-12, 1.0)
    
    # NLL
    if n_classes == 2:
        nll = -np.mean(y_true * np.log(probs_clipped[:, 1]) + (1 - y_true) * np.log(probs_clipped[:, 0]))
    else:
        nll = -np.mean(np.log(probs_clipped[np.arange(len(y_true)), y_true]))
    
    # Brier
    if n_classes == 2:
        brier = np.mean((probs_clipped[:, 1] - y_true) ** 2)
    else:
        one_hot = np.eye(n_classes)[y_true]
        brier = np.mean(np.sum((probs_clipped - one_hot) ** 2, axis=1))
    
    # AUROC / AUPRC
    if n_classes == 2:
        if len(np.unique(y_true)) == 2:
            auroc = roc_auc_score(y_true, probs[:, 1])
            auprc = average_precision_score(y_true, probs[:, 1])
        else:
            auroc = auprc = np.nan
    else:
        binary = label_binarize(y_true, classes=list(range(n_classes)))
        if binary.ndim == 2 and (binary.sum(axis=0) > 0).all():
            auroc = roc_auc_score(binary, probs, average='macro', multi_class='ovr')
            auprc = average_precision_score(binary, probs, average='macro')
        else:
            auroc = auprc = np.nan
    
    return {'auroc': float(auroc), 'auprc': float(auprc), 'nll': float(nll), 'brier': float(brier)}


def bootstrap_paired(
    ce_pred: pd.DataFrame,
    ls_pred: pd.DataFrame,
    n_iter: int = 10000,
    seed: int = 42,
) -> dict:
    """Patient-level paired bootstrap for metric differences.
    
    Resamples patients with replacement, computes metrics on each bootstrap sample,
    returns 95% CI for (LS - CE) differences.
    """
    np.random.seed(seed)
    
    # Merge on patient_id to ensure paired resampling
    ce_patients = ce_pred.groupby('patient_id').apply(lambda g: g).reset_index(drop=True)
    ls_patients = ls_pred.groupby('patient_id').apply(lambda g: g).reset_index(drop=True)
    
    # Get unique patient IDs (should be same for both)
    ce_pids = ce_pred['patient_id'].unique()
    ls_pids = ls_pred['patient_id'].unique()
    common_pids = sorted(set(ce_pids) & set(ls_pids))
    
    n_patients = len(common_pids)
    if n_patients == 0:
        raise ValueError("No common patients between CE and LS predictions")
    
    # Build patient->rows mapping
    ce_by_pid = {pid: ce_pred[ce_pred['patient_id'] == pid] for pid in common_pids}
    ls_by_pid = {pid: ls_pred[ls_pred['patient_id'] == pid] for pid in common_pids}
    
    # Bootstrap
    auroc_diffs = []
    auprc_diffs = []
    nll_diffs = []
    brier_diffs = []
    
    for i in range(n_iter):
        # Sample patients with replacement
        sampled_pids = np.random.choice(common_pids, size=n_patients, replace=True)
        
        # Concatenate rows for sampled patients
        ce_sample = pd.concat([ce_by_pid[pid] for pid in sampled_pids], ignore_index=True)
        ls_sample = pd.concat([ls_by_pid[pid] for pid in sampled_pids], ignore_index=True)
        
        # Compute metrics
        prob_cols = [c for c in ce_sample.columns if c.startswith('prob_')]
        ce_probs = ce_sample[prob_cols].values
        ls_probs = ls_sample[prob_cols].values
        ce_labels = ce_sample['label'].values
        ls_labels = ls_sample['label'].values
        
        ce_metrics = compute_metrics(ce_labels, ce_probs)
        ls_metrics = compute_metrics(ls_labels, ls_probs)
        
        if not (np.isnan(ce_metrics['auroc']) or np.isnan(ls_metrics['auroc'])):
            auroc_diffs.append(ls_metrics['auroc'] - ce_metrics['auroc'])
            auprc_diffs.append(ls_metrics['auprc'] - ce_metrics['auprc'])
            nll_diffs.append(ls_metrics['nll'] - ce_metrics['nll'])
            brier_diffs.append(ls_metrics['brier'] - ce_metrics['brier'])
    
    # Compute 95% CI (percentile method)
    def ci(arr):
        arr = np.array(arr)
        if len(arr) == 0:
            return (np.nan, np.nan)
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))
    
    return {
        'n_iter': n_iter,
        'n_patients': n_patients,
        'auroc_diff': {
            'mean': float(np.mean(auroc_diffs)),
            'ci_95': ci(auroc_diffs),
        },
        'auprc_diff': {
            'mean': float(np.mean(auprc_diffs)),
            'ci_95': ci(auprc_diffs),
        },
        'nll_diff': {
            'mean': float(np.mean(nll_diffs)),
            'ci_95': ci(nll_diffs),
        },
        'brier_diff': {
            'mean': float(np.mean(brier_diffs)),
            'ci_95': ci(brier_diffs),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ce-pred', type=Path, required=True,
                        help='CE test_predictions.csv')
    parser.add_argument('--ls-pred', type=Path, required=True,
                        help='LS test_predictions.csv')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output JSON for bootstrap results')
    parser.add_argument('--n-iter', type=int, default=10000,
                        help='Bootstrap iterations (default: 10000)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    ce_pred = load_predictions(args.ce_pred)
    ls_pred = load_predictions(args.ls_pred)
    
    print(f"CE predictions: {len(ce_pred)} rows, {ce_pred['patient_id'].nunique()} patients")
    print(f"LS predictions: {len(ls_pred)} rows, {ls_pred['patient_id'].nunique()} patients")
    
    result = bootstrap_paired(ce_pred, ls_pred, args.n_iter, args.seed)
    
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=2)
    
    print("\nBootstrap Results (10k iterations):")
    for metric in ['auroc_diff', 'auprc_diff', 'nll_diff', 'brier_diff']:
        m = result[metric]
        print(f"  {metric}: mean={m['mean']:.6f}, 95% CI={m['ci_95']}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())