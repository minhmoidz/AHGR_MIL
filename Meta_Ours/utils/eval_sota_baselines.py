import os
import sys
import argparse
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

def main():
    ap = argparse.ArgumentParser(description="Evaluate 5-fold cross validation for SOTA competitor baselines")
    ap.add_argument("--method", required=True,
                    help="Name of SOTA method (TransMIL, MambaMIL, GMMamba, DSMIL, ACMIL, IBMIL)")
    args = ap.parse_args()
    
    method = args.method
    base_dir = f"/home/minhtt/Gmmamba_ours/results/{method}/TCGA-Lung"
    
    metrics_list = []
    
    for fold in range(5):
        pred_path = os.path.join(base_dir, f"fold_{fold}", "predictions.csv")
        if not os.path.exists(pred_path):
            print(f"Warning: predictions.csv for fold {fold} is missing at {pred_path}. Skipping.")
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
        print(f"Error: No predictions found for {method}.")
        sys.exit(1)
        
    keys = ["auc", "auprc", "f1", "ece", "brier"]
    summary = {}
    for key in keys:
        vals = [m[key] for m in metrics_list]
        summary[key] = (np.mean(vals), np.std(vals))
        
    print(f"| **{method}** | {summary['auc'][0]:.4f} \u00b1 {summary['auc'][1]:.4f} | {summary['auprc'][0]:.4f} \u00b1 {summary['auprc'][1]:.4f} | {summary['f1'][0]:.4f} \u00b1 {summary['f1'][1]:.4f} | {summary['ece'][0]:.4f} \u00b1 {summary['ece'][1]:.4f} | {summary['brier'][0]:.4f} \u00b1 {summary['brier'][1]:.4f} |")

if __name__ == "__main__":
    main()
