#!/usr/bin/env python3
"""
Systematic research experiments for Candidate E calibration.
Tests multiple variants, hyperparameters, and analyzes results.
"""
import os
import json
import subprocess
import pandas as pd
import numpy as np
from pathlib import Path

# Experiment matrix to test
EXPERIMENTS = [
    # Label Smoothing sweep
    {"variant": "LS", "label_smoothing": 0.01, "name": "LS_eps01"},
    {"variant": "LS", "label_smoothing": 0.03, "name": "LS_eps03"},
    {"variant": "LS", "label_smoothing": 0.05, "name": "LS_eps05"},  # Current best
    {"variant": "LS", "label_smoothing": 0.07, "name": "LS_eps07"},
    {"variant": "LS", "label_smoothing": 0.10, "name": "LS_eps10"},
    {"variant": "LS", "label_smoothing": 0.15, "name": "LS_eps15"},
    {"variant": "LS", "label_smoothing": 0.20, "name": "LS_eps20"},
    
    # Focal Loss
    {"variant": "FOCAL", "focal_gamma": 1.0, "name": "Focal_g1"},
    {"variant": "FOCAL", "focal_gamma": 2.0, "name": "Focal_g2"},
    {"variant": "FOCAL", "focal_gamma": 3.0, "name": "Focal_g3"},
    
    # Combined
    {"variant": "LS_FOCAL", "label_smoothing": 0.05, "focal_gamma": 1.0, "name": "LS05_Focal1"},
    {"variant": "LS_ENT", "label_smoothing": 0.05, "lambda_ent": 0.1, "name": "LS05_Ent01"},
    
    # Temperature scaling post-hoc (baseline)
    {"variant": "CE_TS", "name": "CE_TS_posthoc"},
]

# Run on ESCA fold 0 as proxy (fast, 1 epoch smoke)
def run_smoke_experiment(exp_config, fold=0, seed=42, epochs=1):
    """Run a quick smoke test"""
    variant = exp_config["variant"]
    name = exp_config["name"]
    
    cmd = [
        "python", "Meta_Ours/train_candidate_e_fold.py",
        "--run-id", f"research-{name}-fold{fold}",
        "--protocol-id", "CAL-E-RESEARCH",
        "--dataset", "TCGA-ESCA",
        "--fold", str(fold),
        "--variant", variant,
        "--seed", str(seed),
        "--stage", "smoke",
        "--split-csv", f"/home/minhtt/Gmmamba_ours/splits/TCGA-ESCA/fold_{fold}_train_val.csv",
        "--source-split-sha256", "82f396fdfe30f219a57afe33913cb9601858b86bd8f97fe87bdfb9c4a87b79a4",
        "--feature-dir", "/home/minhtt/Gmmamba_ours/data/TCGA-ESCA/features",
        "--feature-manifest", "/home/minhtt/Gmmamba_ours/data/TCGA-ESCA/features/TCGA-ESCA_feature_manifest.json",
        "--output-dir", f"/home/minhtt/Gmmamba_ours/results/candidate_e/research/{name}_fold{fold}",
        "--epochs", str(epochs),
        "--learning-rate", "1e-4",
        "--n-classes", "2",
        "--num-subbags", "10",
        "--num-workers", "4",
        "--device", "cuda"
    ]
    
    # Add variant-specific args
    if "label_smoothing" in exp_config:
        cmd.extend(["--label-smoothing", str(exp_config["label_smoothing"])])
    if "focal_gamma" in exp_config:
        cmd.extend(["--focal-gamma", str(exp_config["focal_gamma"])])
    if "lambda_ent" in exp_config:
        cmd.extend(["--lambda-ent", str(exp_config["lambda_ent"])])
    
    env = os.environ.copy()
    env["PYTHONPATH"] = "/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:" + env.get("PYTHONPATH", "")
    
    print(f"Running {name}...")
    result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    return result.returncode, result.stdout, result.stderr

if __name__ == "__main__":
    print("Research experiment matrix:")
    for exp in EXPERIMENTS:
        print(f"  {exp['name']}: {exp}")
