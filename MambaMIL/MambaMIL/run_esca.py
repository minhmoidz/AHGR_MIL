"""
MambaMIL runner for TCGA-ESCA.
Reads from h5 files directly, supports 5-fold CV.

Usage:
    python run_esca.py \
        --fold 0 \
        --split_csv /workspace/splits/TCGA-ESCA/fold_0.csv \
        --feature_dir /data/TCGA_FEATURES/TCGA-ESCA/TCGA-ESCA/features \
        --output_dir /workspace/results/MambaMIL/TCGA-ESCA/fold_0
"""

import os
import sys
import json
import argparse
import random

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for mod in list(sys.modules.keys()):
    if mod == 'models' or mod.startswith('models.'):
        del sys.modules[mod]
from models.MambaMIL import MambaMIL


class H5Dataset(Dataset):
    def __init__(self, split_df, feature_dir, split):
        self.df = split_df[split_df["split"] == split].reset_index(drop=True)
        self.feature_dir = feature_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with h5py.File(os.path.join(self.feature_dir, row["slide_id"] + ".h5"), "r") as f:
            feat = f["features"][:]
        if feat.ndim == 3:
            feat = feat[0]
        return torch.from_numpy(feat).float(), torch.tensor(int(row["label"]))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def evaluate(loader, model, device):
    model.eval()
    labels_all, probs_all = [], []
    with torch.no_grad():
        for feats, label in loader:
            feats = feats.to(device)
            logits, Y_prob, Y_hat, _, _ = model(feats)
            prob = float(Y_prob[0, 1].detach().cpu())
            labels_all.append(int(label))
            probs_all.append(prob)
    labels_arr = np.array(labels_all)
    probs_arr = np.array(probs_all)
    preds_arr = (probs_arr >= 0.5).astype(int)
    auc = roc_auc_score(labels_arr, probs_arr) if len(np.unique(labels_arr)) > 1 else 0.0
    acc = accuracy_score(labels_arr, preds_arr)
    f1 = f1_score(labels_arr, preds_arr, zero_division=0)
    return acc, auc, f1, labels_arr, probs_arr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--split_csv", required=True)
    parser.add_argument("--feature_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--mambamil_rate", type=int, default=10)
    parser.add_argument("--mambamil_layer", type=int, default=2)
    parser.add_argument("--mambamil_type", type=str, default="SRMamba")
    parser.add_argument("--drop_out", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    seed_all(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    split_df = pd.read_csv(args.split_csv)

    sample_file = next(f for f in os.listdir(args.feature_dir) if f.endswith(".h5"))
    with h5py.File(os.path.join(args.feature_dir, sample_file), "r") as f:
        feat_dim = f["features"].shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = H5Dataset(split_df, args.feature_dir, "train")
    val_ds = H5Dataset(split_df, args.feature_dir, "val")
    test_ds = H5Dataset(split_df, args.feature_dir, "test")

    print(f"[MambaMIL] Dataset sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}", flush=True)
    print(f"[MambaMIL] feature_dim={feat_dim}", flush=True)
    print(f"[MambaMIL] Device: {device}", flush=True)

    model = MambaMIL(
        in_dim=feat_dim,
        n_classes=2,
        dropout=args.drop_out,
        act="gelu",
        rate=args.mambamil_rate,
        type=args.mambamil_type,
        layer=args.mambamil_layer,
    ).to(device)
    print(f"[MambaMIL] Model created: MambaMIL", flush=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epoch, 1e-6)

    train_loader = DataLoader(train_ds, 1, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, 1, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, 1, shuffle=False, num_workers=args.num_workers)

    # Standardized selection: joint val_auc + val_f1, gate epoch >= 15
    best_joint = -1.0
    log_path = os.path.join(args.output_dir, "train.log")
    with open(log_path, "w") as f:
        f.write(f"MambaMIL TCGA-ESCA fold={args.fold} feat_dim={feat_dim}\n")

    for epoch in range(args.epoch):
        model.train()
        total_loss = 0.0
        for feats, label in train_loader:
            feats, label = feats.to(device), label.to(device)
            optimizer.zero_grad()
            logits, Y_prob, Y_hat, _, _ = model(feats)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        val_acc, val_auc, val_f1, _, _ = evaluate(val_loader, model, device)
        avg_loss = total_loss / len(train_loader)
        log_line = f"[MambaMIL] Epoch {epoch:03d}/{args.epoch} | train_loss={avg_loss:.4f} | val_acc={val_acc:.4f} | val_auc={val_auc:.4f} | val_f1={val_f1:.4f}\n"
        print(log_line.strip(), flush=True)
        with open(log_path, "a") as f:
            f.write(log_line)
        if epoch >= 15 and (val_f1 + val_auc) > best_joint:
            best_joint = val_f1 + val_auc
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pth"))

    print("[MambaMIL] Testing best checkpoint...", flush=True)
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pth")))
    test_acc, test_auc, test_f1, labels, probs = evaluate(test_loader, model, device)

    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    pred_df = test_df[["slide_id", "label"]].copy()
    pred_df["prob"] = probs
    pred_df["pred"] = (probs >= 0.5).astype(int)
    pred_df["fold"] = args.fold
    pred_df["split"] = "test"
    pred_csv_path = os.path.join(args.output_dir, "predictions.csv")
    pred_df.to_csv(pred_csv_path, index=False)
    print(f"[MambaMIL] Saved predictions to {pred_csv_path}", flush=True)

    metrics = {"accuracy": float(test_acc), "auc": float(test_auc), "f1": float(test_f1)}
    print(f"[MambaMIL] Test: {metrics}", flush=True)
    metrics_json_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[MambaMIL] Saved metrics to {metrics_json_path}", flush=True)
    config = vars(args)
    config["mamba_backend"] = "native"
    config["native_mamba"] = True
    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        import yaml
        yaml.dump(config, f)


if __name__ == "__main__":
    main()
