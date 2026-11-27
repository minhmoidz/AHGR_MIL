import os
import sys
import numpy as np
import pandas as pd

# Resolve namespace conflict: prepend parent to sys.path and remove utils directory
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
    
utils_dir = os.path.dirname(os.path.abspath(__file__))
while utils_dir in sys.path:
    sys.path.remove(utils_dir)

from evaluate_runs import evaluate_predictions_df

def evaluate_method(method, base_dir, pattern_type="fold_{fold}"):
    metrics_list = []
    
    for fold in range(5):
        if "{fold}" in pattern_type:
            fold_name = pattern_type.format(fold=fold)
        else:
            fold_name = f"fold_{fold}"
            
        pred_path = os.path.join(base_dir, fold_name, "predictions.csv")
        if not os.path.exists(pred_path):
            continue
            
        df = pd.read_csv(pred_path)
        if "probability" in df.columns:
            df = df.rename(columns={"probability": "prob"})
        if "prediction" in df.columns:
            df = df.rename(columns={"prediction": "pred"})
            
        prob_cols = [col for col in df.columns if col.startswith("prob_")]
        n_classes = len(prob_cols) if len(prob_cols) > 0 else 2
        
        if "split" in df.columns:
            test_df = df[df["split"] == "test"]
            if test_df.empty:
                test_df = df
        else:
            test_df = df
            
        metrics = evaluate_predictions_df(test_df, n_classes)
        metrics_list.append(metrics)
        
    if len(metrics_list) == 0:
        return None
        
    keys = ["auc", "auprc", "f1", "ece", "brier"]
    summary = {}
    for key in keys:
        vals = [m[key] for m in metrics_list]
        summary[key] = (np.mean(vals), np.std(vals))
    return summary

def main():
    methods = {
        "TransMIL": ("/home/minhtt/Gmmamba_ours/results/TransMIL/TCGA-ESCA", "fold_{fold}"),
        "MambaMIL": ("/home/minhtt/Gmmamba_ours/results/MambaMIL/TCGA-ESCA", "fold_{fold}"),
        "GMMamba": ("/home/minhtt/Gmmamba_ours/results/GMMamba/TCGA-ESCA", "fold_{fold}"),
        "DSMIL": ("/home/minhtt/Gmmamba_ours/results/DSMIL/TCGA-ESCA", "fold_{fold}"),
        "ACMIL": ("/home/minhtt/Gmmamba_ours/results/ACMIL/TCGA-ESCA", "fold_{fold}"),
        "IBMIL": ("/home/minhtt/Gmmamba_ours/results/IBMIL/TCGA-ESCA", "fold_{fold}"),
        "Ours-GMMamba": ("/home/minhtt/Gmmamba_ours/results/Ours-GMMamba/TCGA-ESCA", "fold_{fold}/v_temp2_cga_ls_cls"),
        "HIER-MIL (Abl-2)": ("/home/minhtt/Gmmamba_ours/results/p5_esca/TCGA-ESCA", "abl2_nowarmup_fold{fold}")
    }
    
    print("| Method | AUROC | AUPRC | Macro-F1 | ECE | Brier |")
    print("|---|---|---|---|---|---|")
    
    for name, (path, pattern) in methods.items():
        summary = evaluate_method(name, path, pattern)
        if summary is None:
            print(f"| **{name}** | N/A | N/A | N/A | N/A | N/A |")
        else:
            print(f"| **{name}** | {summary['auc'][0]:.4f} \u00b1 {summary['auc'][1]:.4f} | {summary['auprc'][0]:.4f} \u00b1 {summary['auprc'][1]:.4f} | {summary['f1'][0]:.4f} \u00b1 {summary['f1'][1]:.4f} | {summary['ece'][0]:.4f} \u00b1 {summary['ece'][1]:.4f} | {summary['brier'][0]:.4f} \u00b1 {summary['brier'][1]:.4f} |")

if __name__ == "__main__":
    main()
