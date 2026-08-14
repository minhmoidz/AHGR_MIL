#!/usr/bin/env python3
import os
import sys
import json
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# CRITICAL: Add Meta_Ours and MambaMIL to sys.path FIRST before importing train_candidate_e_fold
sys.path.insert(0, str(ROOT / "Meta_Ours"))
sys.path.insert(0, str(ROOT / "MambaMIL/MambaMIL"))
sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_candidate_e_fold import (
    AttrArgs,
    ModelBundle,
    atomic_write_json,
    calculate_metrics,
    infer_loader,
    load_checkpoint,
    make_model_args,
    sha256_file,
    CandidateDataset,
    MODEL_STATE_KEYS,
)
from predict_candidate_e_fold import derive_patient_id

def test_fold():
    print("=" * 60, flush=True)
    print("TESTING INFERENCE FOR LUNG FOLD 0 CE", flush=True)
    print("=" * 60, flush=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_dir = ROOT / "data/TCGA-Lung/all_features"
    ckpt_path = ROOT / "results/candidate_e/confirmatory/lung_5fold/fold0/CE/best.ckpt"
    split_csv = ROOT / "splits/TCGA-Lung/fold_0.csv"
    
    checkpoint = load_checkpoint(ckpt_path, map_location=device)
    resolved_config = checkpoint["resolved_config"]
    hashes = checkpoint["hashes"]
    
    model_args = make_model_args(AttrArgs(**resolved_config))
    from models.MambaMIL import MambaMIL, MambaMIL_Classifier, SuperToken_layer
    
    basedmodel = MambaMIL(model_args).to(device)
    super_token_model = SuperToken_layer(model_args).to(device)
    classifymodel = MambaMIL_Classifier(model_args).to(device)
    
    bundle = ModelBundle(
        basedmodel=basedmodel,
        classifymodel=classifymodel,
        memory=None,
        super_token_model=super_token_model,
    )
    
    for key, module in zip(MODEL_STATE_KEYS, bundle.modules()):
        module.load_state_dict(checkpoint[key])
        module.eval()
        
    df_split = pd.read_csv(split_csv)
    df_test = df_split[df_split["split"] == "test"].copy()
    if "patient_id" not in df_test.columns:
        df_test["patient_id"] = df_test["slide_id"].apply(derive_patient_id)
        
    test_dataset = CandidateDataset(df_test, feature_dir)
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=False,
    )
    
    best_sha = sha256_file(ckpt_path)
    print(f"Dataset length: {len(test_dataset)}, starting infer_loader...", flush=True)
    
    test_rows, probs_list = infer_loader(
        bundle, test_loader, df_test, "test", resolved_config, hashes, device, best_sha
    )
    
    print(f"SUCCESS: Got {len(test_rows)} rows!", flush=True)
    y_true = test_rows["label"].values
    y_prob = test_rows["prob_1"].values
    m = calculate_metrics(y_true, y_prob)
    print(f"Metrics: AUROC={m['auroc']:.4f}, AUPRC={m['auprc']:.4f}, NLL={m['nll']:.4f}, Brier={m['brier']:.4f}", flush=True)

if __name__ == "__main__":
    try:
        test_fold()
    except Exception as e:
        print("ERROR:", e, flush=True)
        traceback.print_exc()
