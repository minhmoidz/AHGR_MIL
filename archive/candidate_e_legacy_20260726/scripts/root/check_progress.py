import json
from pathlib import Path
import pandas as pd

def check_progress():
    results_dir = Path("/home/minhtt/Gmmamba_ours/results")
    
    print("=== TCGA-Lung (CandidateE) ===")
    lung_dir = results_dir / "CandidateE/TCGA-Lung"
    if lung_dir.exists():
        for i in range(5):
            metrics_file = lung_dir / f"fold_{i}/metrics.json"
            if metrics_file.exists():
                with open(metrics_file, "r") as f:
                    metrics = json.load(f)
                    print(f"Fold {i}: Val AUROC={metrics['best_val_auroc']:.4f}, Test AUROC={metrics['test_auroc']:.4f}")
            else:
                print(f"Fold {i}: Not finished/crashed")
                
    print("\n=== TCGA-RCC_Sample (CandidateE_RCC_Sample) ===")
    rcc_dir = results_dir / "CandidateE_RCC_Sample/TCGA-RCC_Sample"
    if rcc_dir.exists():
        for i in range(5):
            metrics_file = rcc_dir / f"fold_{i}/metrics.json"
            if metrics_file.exists():
                with open(metrics_file, "r") as f:
                    metrics = json.load(f)
                    print(f"Fold {i}: Val AUROC={metrics['best_val_auroc']:.4f}, Test AUROC={metrics['test_auroc']:.4f}")
            else:
                print(f"Fold {i}: Not finished/crashed")

if __name__ == "__main__":
    check_progress()
