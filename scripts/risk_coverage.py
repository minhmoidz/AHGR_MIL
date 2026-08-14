#!/usr/bin/env python3
"""Risk-Coverage Analysis for Selective Prediction in WSI MIL.

Computes:
- AURC (Area Under Risk-Coverage Curve)
- Risk at coverage levels: 70%, 80%, 90%, 95%
- Selective net benefit
- ECE at high-confidence bins
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss


def risk_coverage_curve(probs: np.ndarray, labels: np.ndarray, n_bins: int = 1000) -> dict:
    """Compute risk-coverage curve using confidence as selection criterion.
    
    Args:
        probs: (N, C) predicted probabilities
        labels: (N,) true labels
        n_bins: number of coverage points
    
    Returns:
        dict with coverage, risk arrays and AURC
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)
    errors = 1.0 - correct
    
    # Sort by confidence descending
    sort_idx = np.argsort(-confidences)
    errors_sorted = errors[sort_idx]
    
    # Cumulative risk (error rate) at each coverage
    n = len(errors)
    coverages = np.arange(1, n + 1) / n
    risks = np.cumsum(errors_sorted) / np.arange(1, n + 1)
    
    # AURC = area under risk-coverage curve
    # Using trapezoidal rule
    aurc = np.trapz(risks, coverages)
    
    # Risk at specific coverage levels
    target_coverages = [0.70, 0.80, 0.90, 0.95]
    risk_at_cov = {}
    for cov in target_coverages:
        if cov <= coverages[-1]:
            idx = np.searchsorted(coverages, cov, side='left')
            if idx < len(risks):
                risk_at_cov[f'risk_at_{int(cov*100)}pct'] = float(risks[idx])
            else:
                risk_at_cov[f'risk_at_{int(cov*100)}pct'] = float(risks[-1])
    
    return {
        'coverages': coverages.tolist(),
        'risks': risks.tolist(),
        'aurc': float(aurc),
        **risk_at_cov,
    }


def high_confidence_metrics(probs: np.ndarray, labels: np.ndarray, thresholds: list = [0.90, 0.95]) -> dict:
    """Metrics at high confidence thresholds."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    
    results = {}
    for thresh in thresholds:
        mask = confidences >= thresh
        if mask.sum() == 0:
            results[f'cov_at_{int(thresh*100)}pct'] = 0.0
            results[f'acc_at_{int(thresh*100)}pct'] = 0.0
            results[f'err_at_{int(thresh*100)}pct'] = 0.0
            continue
        cov = mask.mean()
        acc = (predictions[mask] == labels[mask]).mean()
        err = 1.0 - acc
        results[f'cov_at_{int(thresh*100)}pct'] = float(cov)
        results[f'acc_at_{int(thresh*100)}pct'] = float(acc)
        results[f'err_at_{int(thresh*100)}pct'] = float(err)
    
    return results


def ece_binned(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (top-label)."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)
    
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)
    return ece / len(labels)


def selective_net_benefit(probs: np.ndarray, labels: np.ndarray) -> dict:
    """Selective net benefit: area between oracle and model risk-coverage curves.
    
    Oracle sorts by correctness (errors first), model sorts by confidence.
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)
    errors = 1.0 - correct
    n = len(errors)
    
    # Model curve (sort by confidence desc)
    model_idx = np.argsort(-confidences)
    model_risks = np.cumsum(errors[model_idx]) / np.arange(1, n + 1)
    
    # Oracle curve (sort by error asc - i.e., correct first)
    oracle_idx = np.argsort(errors)  # correct first, then errors
    oracle_risks = np.cumsum(errors[oracle_idx]) / np.arange(1, n + 1)
    
    coverages = np.arange(1, n + 1) / n
    
    # SNB = integral of (oracle_risk - model_risk) over coverage
    # Lower is better (model closer to oracle)
    snb = np.trapz(oracle_risks - model_risks, coverages)
    
    return {
        'selective_net_benefit': float(snb),
        'model_risks': model_risks.tolist(),
        'oracle_risks': oracle_risks.tolist(),
    }


def analyze_predictions(pred_path: Path, output_path: Path, method_name: str = "") -> dict:
    """Full risk-coverage analysis on prediction CSV."""
    df = pd.read_csv(pred_path)
    
    # Extract probabilities
    prob_cols = [c for c in df.columns if c.startswith('prob_')]
    probs = df[prob_cols].values
    labels = df['label'].values
    
    # Core analyses
    rc = risk_coverage_curve(probs, labels)
    hc = high_confidence_metrics(probs, labels)
    snb = selective_net_benefit(probs, labels)
    ece = ece_binned(probs, labels)
    
    # Overall metrics
    preds = probs.argmax(axis=1)
    acc = accuracy_score(labels, preds)
    nll = log_loss(labels, probs, labels=list(range(probs.shape[1])))
    
    result = {
        'method': method_name,
        'n_samples': int(len(labels)),
        'accuracy': float(acc),
        'nll': float(nll),
        'ece': float(ece),
        'aurc': rc['aurc'],
        'risk_at_70pct': rc.get('risk_at_70pct'),
        'risk_at_80pct': rc.get('risk_at_80pct'),
        'risk_at_90pct': rc.get('risk_at_90pct'),
        'risk_at_95pct': rc.get('risk_at_95pct'),
        'cov_at_90pct': hc.get('cov_at_90pct'),
        'acc_at_90pct': hc.get('acc_at_90pct'),
        'err_at_90pct': hc.get('err_at_90pct'),
        'cov_at_95pct': hc.get('cov_at_95pct'),
        'acc_at_95pct': hc.get('acc_at_95pct'),
        'err_at_95pct': hc.get('err_at_95pct'),
        'selective_net_benefit': snb['selective_net_benefit'],
    }
    
    # Save detailed curves
    curves = {
        'coverages': rc['coverages'],
        'risks': rc['risks'],
        'oracle_risks': snb['oracle_risks'],
        'model_risks': snb['model_risks'],
    }
    curves_path = output_path.with_name(f"{output_path.stem}_curves.json")
    with open(curves_path, 'w') as f:
        json.dump(curves, f, indent=2)
    
    # Save summary
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"[{method_name}] AURC: {result['aurc']:.6f} | "
          f"Risk@90%: {result['risk_at_90pct']:.6f} | "
          f"Risk@95%: {result['risk_at_95pct']:.6f} | "
          f"SNB: {result['selective_net_benefit']:.6f} | "
          f"ECE: {result['ece']:.6f}")
    
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pred-dir', type=Path, required=True,
                        help='Directory containing val_predictions.csv')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output JSON path')
    parser.add_argument('--method-name', type=str, default='',
                        help='Method name for labeling')
    args = parser.parse_args()
    
    pred_file = args.pred_dir / 'val_predictions.csv'
    if not pred_file.exists():
        pred_file = args.pred_dir / 'predictions.csv'
    if not pred_file.exists():
        raise FileNotFoundError(f"No predictions found in {args.pred_dir}")
    
    analyze_predictions(pred_file, args.output, args.method_name)
    return 0


if __name__ == '__main__':
    sys.exit(main())