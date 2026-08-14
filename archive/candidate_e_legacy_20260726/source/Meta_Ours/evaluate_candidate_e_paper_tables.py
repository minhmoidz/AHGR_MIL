#!/usr/bin/env python3
"""Post-training evaluation and paper table generator for Candidate E 5-Fold Runs.

Reads fold prediction CSVs from results/CandidateE/, computes pooled out-of-fold metrics,
and generates LaTeX paper tables for TCGA-ESCA and TCGA-Lung.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import sys

ROOT = Path("/home/minhtt/Gmmamba_ours")
sys.path.insert(0, str(ROOT / "reports/analyses"))
from candidate_a_core import base_metrics

CANDIDATE_E_DIR = ROOT / "results/CandidateE"
OUT_TABLES_DIR = ROOT / "reports/analyses/paper_tables"
OUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)


import ast
import re

def evaluate_dataset(dataset_name: str, base_dir: Path) -> dict:
    ds_dir = base_dir / dataset_name
    if not ds_dir.exists():
        print(f"[SKIP] Directory {ds_dir} does not exist yet.")
        return {}

    fold_dfs = []
    for fold in range(5):
        pred_csv = ds_dir / f"fold_{fold}/predictions.csv"
        if pred_csv.exists():
            df = pd.read_csv(pred_csv)
            df["fold"] = fold
            fold_dfs.append(df)

    if len(fold_dfs) != 5:
        print(f"[WARNING] Found {len(fold_dfs)}/5 prediction CSVs for {dataset_name}. Metrics might be incomplete.")
    if not fold_dfs:
        return {}

    pooled_df = pd.concat(fold_dfs, ignore_index=True)
    prob_col = 'prob' if 'prob' in pooled_df.columns else 'probs'
    pooled_df = pooled_df.dropna(subset=[prob_col, 'label'])
    
    # Parse probabilities safely
    raw_probs = pooled_df[prob_col].values
    if len(raw_probs) == 0:
        return {}

    if isinstance(raw_probs[0], str) and ("[" in raw_probs[0]):
        # Parse list strings like "[0.1, 0.2, 0.7]"
        parsed = []
        for p_str in raw_probs:
            clean_str = re.sub(r'\s+', ',', p_str.strip().replace('[ ', '[').replace(' ]', ']'))
            clean_str = clean_str.replace(',]', ']')
            try:
                parsed.append(ast.literal_eval(clean_str))
            except:
                parsed.append([float(x) for x in p_str.strip('[]').split()])
        probs_2d = np.array(parsed)
    elif isinstance(raw_probs[0], (list, np.ndarray)):
        probs_2d = np.vstack(raw_probs)
    else:
        # Binary float probs
        probs_2d = np.column_stack([1.0 - raw_probs, raw_probs])

    # Final sanity check to drop any rows that ended up as NaN in probs_2d
    valid_mask = ~np.isnan(probs_2d).any(axis=1)
    probs_2d = probs_2d[valid_mask]
    labels = pooled_df["label"].values[valid_mask]

    if len(labels) == 0:
        return {}

    metrics = base_metrics(labels, probs_2d)

    print(f"\n==================================================================")
    print(f"  POOLED RESULTS FOR {dataset_name}")
    print(f"==================================================================")
    print(f"  Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"  AUROC:    {metrics['auroc']:.4f}")
    print(f"  AUPRC:    {metrics['auprc']:.4f}")
    print(f"  ECE10:    {metrics['ece10_toplabel']:.4f}")
    print(f"  NLL:      {metrics['nll']:.4f}")
    print(f"  Brier:    {metrics['brier']:.4f}")

    return metrics

def generate_latex_table(metrics_dict: dict, out_file: Path):
    latex_str = "\\begin{table}[htbp]\n"
    latex_str += "\\centering\n"
    latex_str += "\\caption{Performance of Candidate E across TCGA Datasets (5-Fold CV)}\n"
    latex_str += "\\begin{tabular}{lcccccc}\n"
    latex_str += "\\toprule\n"
    latex_str += "\\textbf{Dataset / Setting} & \\textbf{Accuracy} & \\textbf{AUROC} & \\textbf{AUPRC} & \\textbf{ECE} & \\textbf{NLL} & \\textbf{Brier} \\\\\n"
    latex_str += "\\midrule\n"
    
    for name, m in metrics_dict.items():
        if not m:
            continue
        latex_str += f"{name} & {m['accuracy']*100:.2f}\\% & {m['auroc']:.4f} & {m['auprc']:.4f} & {m['ece10_toplabel']:.4f} & {m['nll']:.4f} & {m['brier']:.4f} \\\\\n"
    
    latex_str += "\\bottomrule\n"
    latex_str += "\\end{tabular}\n"
    latex_str += "\\end{table}\n"
    
    out_file.write_text(latex_str, encoding="utf-8")
    print(f"\n[LaTeX Table saved to {out_file}]")
    print(latex_str)

def main():
    print("Evaluating Candidate E 5-Fold Trained Models...")
    
    results = {}
    results["TCGA-ESCA (Ours)"] = evaluate_dataset("TCGA-ESCA", ROOT / "results/CandidateE")
    results["TCGA-Lung (Ours)"] = evaluate_dataset("TCGA-Lung", ROOT / "results/CandidateE")
    results["TCGA-RCC (Ours)"] = evaluate_dataset("TCGA-RCC_Sample", ROOT / "results/CandidateE_RCC_Sample")
    
    results["Ablation (-Cal) ESCA"] = evaluate_dataset("TCGA-ESCA", ROOT / "results/Ablation_CECal")
    results["Ablation (-Dis) ESCA"] = evaluate_dataset("TCGA-ESCA", ROOT / "results/Ablation_CEDis")

    summary_file = ROOT / "reports/analyses/candidate_e_final_metrics.json"
    summary_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    
    latex_file = OUT_TABLES_DIR / "candidate_e_performance_table.tex"
    generate_latex_table(results, latex_file)

if __name__ == "__main__":
    main()
