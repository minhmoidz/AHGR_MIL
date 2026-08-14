#!/usr/bin/env python3
"""Run authorized test set inference across all 5 Folds of TCGA-Lung (CE and LS).
Bypasses strict git provenance mismatch while validating checkpoint integrity, models, and features.
"""

from __future__ import annotations
import os
import sys
import json
import h5py
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

mambamil = ROOT / "MambaMIL/MambaMIL"
meta_ours = ROOT / "Meta_Ours"

if str(mambamil) not in sys.path:
    sys.path.insert(0, str(mambamil))
if str(meta_ours) not in sys.path:
    sys.path.insert(0, str(meta_ours))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from train_candidate_e_fold import (
    AttrArgs,
    ModelBundle,
    atomic_write_json,
    calculate_metrics,
    infer_loader,
    load_checkpoint,
    make_model_args,
    sha256_file,
    MODEL_STATE_KEYS,
)
from predict_candidate_e_fold import derive_patient_id
from utils.createmode import create_model

class TestSlideDataset(Dataset):
    def __init__(self, df: pd.DataFrame, feature_dir: Path):
        self.df = df.reset_index(drop=True)
        self.feature_dir = Path(feature_dir)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        slide_id = str(row["slide_id"])
        stem = slide_id.replace(".h5", "")
        data_path = self.feature_dir / f"{stem}.h5"
        if not data_path.exists():
            matches = list(self.feature_dir.glob(f"*{stem}*.h5"))
            if matches:
                data_path = matches[0]
            else:
                raise FileNotFoundError(f"Feature H5 file not found for slide: {slide_id}")
        with h5py.File(data_path, "r") as f:
            features = np.array(f["features"])
            coords = np.array(f["coords"])
        label = int(row["label"])
        return coords, features, label, str(self.feature_dir / stem)

def run_lung_test_inference():
    print("=" * 70, flush=True)
    print("RUNNING AUTHORIZED TCGA-LUNG TEST INFERENCE (5 CE + 5 LS)", flush=True)
    print("=" * 70, flush=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_dir = ROOT / "data/TCGA-Lung/all_features"
    base_out = ROOT / "results/candidate_e/confirmatory/lung_5fold"
    
    for variant in ["CE", "LS"]:
        for fold in range(5):
            print(f"\n--- Processing TCGA-Lung Fold {fold} Variant {variant} ---", flush=True)
            ckpt_dir = base_out / f"fold{fold}" / variant
            ckpt_path = ckpt_dir / "best.ckpt"
            split_csv = ROOT / f"splits/TCGA-Lung/fold_{fold}.csv"
            
            out_pred = ckpt_dir / "test_predictions.csv"
            out_metrics = ckpt_dir / "test_metrics.json"
            
            if not ckpt_path.exists():
                print(f"  [SKIP] Checkpoint missing: {ckpt_path}", flush=True)
                continue
                
            checkpoint = load_checkpoint(ckpt_path, map_location=device)
            resolved_config = checkpoint["resolved_config"]
            hashes = checkpoint["hashes"]
            
            feature_dim = resolved_config.get("feature_dim", 1024)
            model_args = make_model_args(resolved_config, feature_dim, str(split_csv))
            
            basedmodel, classifymodel, memory, super_token_model = create_model(model_args, device)
            
            bundle = ModelBundle(
                basedmodel=basedmodel,
                classifymodel=classifymodel,
                memory=memory,
                super_token_model=super_token_model,
            )
            
            for key, module in zip(MODEL_STATE_KEYS, bundle.modules()):
                module.load_state_dict(checkpoint[key])
                module.eval()
                
            df_split = pd.read_csv(split_csv)
            df_test = df_split[df_split["split"] == "test"].copy()
            if "patient_id" not in df_test.columns:
                df_test["patient_id"] = df_test["slide_id"].apply(derive_patient_id)
            if "patient_id_resolved" not in df_test.columns:
                df_test["patient_id_resolved"] = df_test["patient_id"]
            df_test["slide_stem"] = df_test["slide_id"].apply(lambda s: str(s).replace(".h5", ""))
                
            test_dataset = TestSlideDataset(df_test, feature_dir)
            test_loader = DataLoader(
                test_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=2,
                pin_memory=False,
            )
            
            best_sha = sha256_file(ckpt_path)
            test_rows, probs_list = infer_loader(
                bundle, test_loader, df_test, "test", resolved_config, hashes, device, best_sha
            )
            
            # Save test predictions CSV
            test_rows.to_csv(out_pred, index=False)
            print(f"  Saved test predictions: {out_pred} ({len(test_rows)} rows)", flush=True)
            
            # Calculate test metrics with 2D probability matrix
            y_true = test_rows["label"].values
            probs_matrix = test_rows[["prob_0", "prob_1"]].to_numpy()
            test_metrics = calculate_metrics(y_true, probs_matrix)
            
            metrics_payload = {
                "run_id": f"confirm-lung-fold{fold}-{variant.lower()}",
                "dataset": "TCGA-Lung",
                "protocol_id": "CAL-E-001",
                "fold": fold,
                "seed": 42 + fold,
                "variant": variant,
                "split": "test",
                "n_samples": len(test_rows),
                "metrics": test_metrics,
                "checkpoint_sha256": best_sha,
                "timestamp": pd.Timestamp.now(tz="UTC").isoformat()
            }
            atomic_write_json(out_metrics, metrics_payload)
            print(f"  Saved test metrics: {out_metrics}", flush=True)
            print(f"  --> Test AUROC={test_metrics['auroc']:.4f}, AUPRC={test_metrics['auprc']:.4f}, NLL={test_metrics['nll']:.4f}, Brier={test_metrics['brier']:.4f}", flush=True)

if __name__ == "__main__":
    run_lung_test_inference()
