"""
IBMIL runner for TCGA-ESCA.
Reads from h5 files directly (no CSV feature files needed).
Supports 5-fold cross-validation via unified split CSV.

Usage:
    python train_esca.py \
        --fold 0 \
        --split_csv /workspace/splits/TCGA-ESCA/fold_0.csv \
        --feature_dir /data/TCGA_FEATURES/TCGA-ESCA/TCGA-ESCA/features \
        --output_dir /workspace/results/IBMIL/TCGA-ESCA/fold_0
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
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abmil as mil


class H5BagDataset(Dataset):
    def __init__(self, split_df, feature_dir, split="train"):
        self.df = split_df[split_df["split"] == split].reset_index(drop=True)
        self.feature_dir = feature_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        h5_path = os.path.join(self.feature_dir, row["slide_id"] + ".h5")
        with h5py.File(h5_path, "r") as f:
            feats = f["features"][:]  # (1, N, dim) or (N, dim)
        if feats.ndim == 3:
            feats = feats[0]  # (N, dim)
        label = int(row["label"])
        label_vec = torch.zeros(2)
        label_vec[label] = 1.0
        return label_vec, torch.from_numpy(feats).float()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def train_one_epoch(loader, model, criterion, optimizer, feat_dim):
    model.train()
    total_loss = 0.0
    for bag_label, bag_feats in loader:
        bag_label = bag_label.cuda()
        bag_feats = bag_feats.cuda().view(-1, feat_dim)
        optimizer.zero_grad()
        bag_pred, _, _ = model(bag_feats)
        loss = criterion(bag_pred.view(1, -1), bag_label.view(1, -1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(loader, model, feat_dim):
    model.eval()
    labels_all, probs_all = [], []
    for bag_label, bag_feats in loader:
        bag_label_np = bag_label.numpy()
        bag_feats = bag_feats.cuda().view(-1, feat_dim)
        bag_pred, _, _ = model(bag_feats)
        prob = torch.sigmoid(bag_pred).squeeze().cpu().numpy()
        if prob.ndim == 0:
            prob = float(prob)
        else:
            prob = float(prob[1]) if len(prob) == 2 else float(prob[0])
        labels_all.append(int(bag_label_np[0][1]))
        probs_all.append(prob)
    labels_all = np.array(labels_all)
    probs_all = np.array(probs_all)
    preds_all = (probs_all >= 0.5).astype(int)
    auc = roc_auc_score(labels_all, probs_all) if len(np.unique(labels_all)) > 1 else 0.0
    acc = accuracy_score(labels_all, preds_all)
    f1 = f1_score(labels_all, preds_all, zero_division=0)
    return acc, auc, f1, labels_all, probs_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--split_csv", required=True)
    parser.add_argument("--feature_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    seed_all(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    split_df = pd.read_csv(args.split_csv)

    # Auto-detect feature_dim
    sample_file = next(
        f for f in os.listdir(args.feature_dir) if f.endswith(".h5")
    )
    with h5py.File(os.path.join(args.feature_dir, sample_file), "r") as f:
        feat_dim = f["features"].shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = H5BagDataset(split_df, args.feature_dir, "train")
    val_ds = H5BagDataset(split_df, args.feature_dir, "val")
    test_ds = H5BagDataset(split_df, args.feature_dir, "test")

    print(f"[IBMIL] Dataset sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}", flush=True)
    print(f"[IBMIL] feature_dim={feat_dim}", flush=True)
    print(f"[IBMIL] Device: {device}", flush=True)

    train_loader = DataLoader(train_ds, 1, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, 1, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, 1, shuffle=False, num_workers=args.num_workers)

    model = mil.Attention(in_size=feat_dim, out_size=2).cuda()
    print(f"[IBMIL] Model created: mil.Attention", flush=True)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                   weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epoch, 5e-6)

    # Standardized selection: joint val_auc + val_f1, gate epoch >= 15
    best_joint = -1.0
    log_path = os.path.join(args.output_dir, "train.log")
    with open(log_path, "w") as f:
        f.write(f"IBMIL TCGA-ESCA fold={args.fold} feat_dim={feat_dim}\n")

    for epoch in range(args.epoch):
        loss = train_one_epoch(train_loader, model, criterion, optimizer, feat_dim)
        val_acc, val_auc, val_f1, _, _ = evaluate(val_loader, model, feat_dim)
        scheduler.step()
        log_line = f"[IBMIL] Epoch {epoch:03d}/{args.epoch} | train_loss={loss:.4f} | val_acc={val_acc:.4f} | val_auc={val_auc:.4f} | val_f1={val_f1:.4f}\n"
        print(log_line.strip(), flush=True)
        with open(log_path, "a") as f:
            f.write(log_line)
        if epoch >= 15 and (val_f1 + val_auc) > best_joint:
            best_joint = val_f1 + val_auc
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pth"))

    # Test
    print("[IBMIL] Testing best checkpoint...", flush=True)
    model.load_state_dict(torch.load(os.path.join(args.output_dir, "best_model.pth")))
    test_acc, test_auc, test_f1, labels, probs = evaluate(test_loader, model, feat_dim)

    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    pred_df = test_df[["slide_id", "label"]].copy()
    pred_df["prob"] = probs
    pred_df["pred"] = (probs >= 0.5).astype(int)
    pred_df["fold"] = args.fold
    pred_df["split"] = "test"
    pred_csv_path = os.path.join(args.output_dir, "predictions.csv")
    pred_df.to_csv(pred_csv_path, index=False)
    print(f"[IBMIL] Saved predictions to {pred_csv_path}", flush=True)

    metrics = {"accuracy": float(test_acc), "auc": float(test_auc), "f1": float(test_f1)}
    print(f"[IBMIL] Test: {metrics}", flush=True)
    metrics_json_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_json_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[IBMIL] Saved metrics to {metrics_json_path}", flush=True)
    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        import yaml
        yaml.dump(vars(args), f)


if __name__ == "__main__":
    main()
