#!/usr/bin/env python3
"""Cross-fitted Temperature Scaling for validation predictions.

Per TRC §8: For validation proxy assessment, temperature fitting and scoring
must be separated by predeclared cross-fitting within validation predictions.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from scipy.optimize import minimize_scalar


def temperature_scale(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to logits."""
    scaled_logits = logits / temperature
    probs = torch.softmax(torch.from_numpy(scaled_logits), dim=-1).numpy()
    return probs


def nll_loss(temperature: float, logits: np.ndarray, labels: np.ndarray) -> float:
    """NLL for temperature optimization."""
    probs = temperature_scale(logits, temperature)
    probs = np.clip(probs, 1e-12, 1.0)
    n_classes = probs.shape[1]
    if n_classes == 2:
        return -np.mean(labels * np.log(probs[:, 1]) + (1 - labels) * np.log(probs[:, 0]))
    else:
        return -np.mean(np.log(probs[np.arange(len(labels)), labels]))


def ece_score(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (top-label)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)
    return ece / len(labels)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Find optimal temperature via scalar optimization."""
    result = minimize_scalar(
        lambda t: nll_loss(t, logits, labels),
        bounds=(0.05, 10.0),
        method='bounded'
    )
    return result.x


def cross_fit_ts(
    val_pred_path: Path,
    n_folds: int = 5,
    seed: int = 42,
) -> dict:
    """Cross-fitted temperature scaling on validation predictions."""
    df = pd.read_csv(val_pred_path)
    
    # Extract logits and labels
    n_classes = len([c for c in df.columns if c.startswith('logit_')])
    logits = df[[f'logit_{i}' for i in range(n_classes)]].values
    labels = df['label'].values
    
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    all_probs_ts = np.zeros_like(logits, dtype=float)
    all_temperatures = []
    
    for fold, (train_idx, test_idx) in enumerate(kf.split(logits)):
        # Fit temperature on train folds
        temp = fit_temperature(logits[train_idx], labels[train_idx])
        all_temperatures.append(temp)
        
        # Apply to test fold
        all_probs_ts[test_idx] = temperature_scale(logits[test_idx], temp)
    
    # Compute metrics on TS-corrected probabilities
    preds_ts = all_probs_ts.argmax(axis=1)
    acc = (preds_ts == labels).mean()
    
    # NLL
    probs_clipped = np.clip(all_probs_ts, 1e-12, 1.0)
    if n_classes == 2:
        nll = -np.mean(labels * np.log(probs_clipped[:, 1]) + (1 - labels) * np.log(probs_clipped[:, 0]))
        auroc = None  # need sklearn
        auprc = None
    else:
        nll = -np.mean(np.log(probs_clipped[np.arange(len(labels)), labels]))
    
    # Brier
    if n_classes == 2:
        brier = np.mean((probs_clipped[:, 1] - labels) ** 2)
    else:
        one_hot = np.eye(n_classes)[labels]
        brier = np.mean(np.sum((probs_clipped - one_hot) ** 2, axis=1))
    
    # ECE
    ece = ece_score(all_probs_ts, labels)
    
    return {
        'temperatures': all_temperatures,
        'mean_temperature': float(np.mean(all_temperatures)),
        'nll': float(nll),
        'brier': float(brier),
        'ece': float(ece),
        'accuracy': float(acc),
        'n_folds': n_folds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val-predictions', type=Path, required=True,
                        help='Path to val_predictions.csv from training')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output JSON for TS results')
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    result = cross_fit_ts(args.val_predictions, args.n_folds, args.seed)
    
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"Cross-fitted TS complete:")
    print(f"  Mean temperature: {result['mean_temperature']:.4f}")
    print(f"  NLL: {result['nll']:.6f}")
    print(f"  Brier: {result['brier']:.6f}")
    print(f"  ECE: {result['ece']:.6f}")
    print(f"  Accuracy: {result['accuracy']:.6f}")
    print(f"  Per-fold temps: {[f'{t:.4f}' for t in result['temperatures']]}")
    print(f"  Output: {args.output}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())