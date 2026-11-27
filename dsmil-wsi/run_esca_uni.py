"""
DSMIL Clean Runner/Adapter for TCGA-ESCA.
Reads from h5 files directly using unified split CSVs.
Preserves official DSMIL network architecture and training logic.

Usage:
    python run_esca_uni.py \
        --fold 0 \
        --split_csv /home/minhtt/Gmmamba_ours/splits/TCGA-ESCA/fold_0.csv \
        --feature_dir /data/TCGA_FEATURES/TCGA-ESCA/TCGA-ESCA/features \
        --output_dir /home/minhtt/Gmmamba_ours/results/DSMIL/TCGA-ESCA/fold_0 \
        --epoch 100 \
        --lr 0.0002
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

# Insert dsmil-wsi directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsmil as mil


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
        label_vec = np.zeros(2)
        label_vec[label] = 1.0
        pid = row["patient_id"] if "patient_id" in row else None
        return torch.from_numpy(label_vec).float(), torch.from_numpy(feats).float(), row["slide_id"], pid


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def train_one_epoch(loader, model, criterion, optimizer, feat_dim, label_smoothing=0.0):
    model.train()
    total_loss = 0.0
    for bag_label, bag_feats, _ in loader:
        bag_label = bag_label.cuda().view(1, -1)  # (1, 2)
        if label_smoothing > 0.0:
            bag_label = bag_label * (1.0 - label_smoothing) + (label_smoothing / 2.0)
        bag_feats = bag_feats.cuda().view(-1, feat_dim)  # (N, feat_dim)
        
        optimizer.zero_grad()
        ins_prediction, bag_prediction, _, _ = model(bag_feats)
        max_prediction, _ = torch.max(ins_prediction, 0)
        
        bag_loss = criterion(bag_prediction.view(1, -1), bag_label)
        max_loss = criterion(max_prediction.view(1, -1), bag_label)
        loss = 0.5 * bag_loss + 0.5 * max_loss
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(loader, model, feat_dim, output_dir=None, split_csv=None, fold=None):
    model.eval()
    labels_all, probs_all, slide_ids, patient_ids = [], [], [], []
    for item in loader:
        bag_label, bag_feats = item[0], item[1]
        slide_id = item[2]
        pid = item[3] if len(item) > 3 else None
        bag_label_np = bag_label.squeeze(0).numpy()  # (2,)
        bag_feats = bag_feats.cuda().view(-1, feat_dim)
        
        _, bag_pred, _, _ = model(bag_feats)
        prob = torch.sigmoid(bag_pred).squeeze(0).cpu().numpy()  # (2,)
        
        labels_all.append(int(bag_label_np[1]))
        probs_all.append(float(prob[1]))
        slide_ids.append(slide_id[0])
        patient_ids.append(pid[0] if pid is not None else None)
        
    labels_all = np.array(labels_all)
    probs_all = np.array(probs_all)
    preds_all = (probs_all >= 0.5).astype(int)
    
    auc = roc_auc_score(labels_all, probs_all) if len(np.unique(labels_all)) > 1 else 0.0
    acc = accuracy_score(labels_all, preds_all)
    f1 = f1_score(labels_all, preds_all, zero_division=0)
    
    if output_dir is not None:
        df_pred = pd.DataFrame({
            "slide_id": slide_ids,
            "label": labels_all,
            "prob": probs_all,
            "pred": preds_all,
            "patient_id": patient_ids,
            "fold": fold,
            "split": "test",
        })
        df_pred.to_csv(os.path.join(output_dir, "predictions.csv"), index=False)
        
    return acc, auc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--split_csv", required=True)
    parser.add_argument("--feature_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--label_smoothing", "--ls", type=float, default=0.0)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    seed_all(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Save running config
    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        import yaml
        yaml.dump(vars(args), f)

    split_df = pd.read_csv(args.split_csv)

    # Auto-detect feature_dim
    sample_file = next(f for f in os.listdir(args.feature_dir) if f.endswith(".h5"))
    with h5py.File(os.path.join(args.feature_dir, sample_file), "r") as f:
        feat_dim = f["features"].shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = H5BagDataset(split_df, args.feature_dir, "train")
    val_ds = H5BagDataset(split_df, args.feature_dir, "val")
    test_ds = H5BagDataset(split_df, args.feature_dir, "test")

    print(f"[DSMIL] Dataset sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}", flush=True)
    print(f"[DSMIL] feature_dim={feat_dim}", flush=True)
    print(f"[DSMIL] Device: {device}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    # Init unmodified DSMIL model
    i_classifier = mil.FCLayer(in_size=feat_dim, out_size=2).cuda()
    b_classifier = mil.BClassifier(input_size=feat_dim, output_class=2, nonlinear=1).cuda()
    model = mil.MILNet(i_classifier, b_classifier).cuda()
    
    # Sparse initialization as in official train_tcga.py
    def apply_sparse_init(m):
        if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv1d)):
            nn.init.orthogonal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    model.apply(apply_sparse_init)
    
    print(f"[DSMIL] Model created: mil.MILNet", flush=True)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.9), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epoch, 5e-6)

    # Standardized selection: joint val_auc + val_f1, gate ep >= 15
    best_joint = -1.0
    patience = 30
    patience_counter = 0

    log_path = os.path.join(args.output_dir, "train.log")
    with open(log_path, "w") as f:
        f.write(f"DSMIL TCGA-ESCA fold={args.fold} feat_dim={feat_dim}\n")

    for ep in range(1, args.epoch + 1):
        train_loss = train_one_epoch(train_loader, model, criterion, optimizer, feat_dim, label_smoothing=args.label_smoothing)
        val_acc, val_auc, val_f1 = evaluate(val_loader, model, feat_dim, fold=args.fold)
        test_acc, test_auc, test_f1 = evaluate(test_loader, model, feat_dim, fold=args.fold)

        scheduler.step()

        log_str = f"Epoch {ep:03d} | TrainLoss: {train_loss:.4f} | ValAUC: {val_auc:.4f} | ValAcc: {val_acc:.4f} | TestAUC: {test_auc:.4f} | TestAcc: {test_acc:.4f}\n"
        print(log_str.strip(), flush=True)
        with open(log_path, "a") as f:
            f.write(log_str)

        # Early stopping based on Val AUC
        if ep >= 15 and (val_f1 + val_auc) > best_joint:
            best_joint = val_f1 + val_auc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), os.path.join(args.output_dir, "best_model.pth"))
            # Save test predictions and metrics.json
            evaluate(test_loader, model, feat_dim, output_dir=args.output_dir, fold=args.fold)
            metrics = {
                "accuracy": float(test_acc),
                "auc": float(test_auc),
                "f1": float(test_f1)
            }
            with open(os.path.join(args.output_dir, "metrics.json"), "w") as mf:
                json.dump(metrics, mf)
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"[Early Stopping] Patience of {patience} epochs reached at epoch {ep}.", flush=True)
            with open(log_path, "a") as f:
                f.write(f"[Early Stopping] Patience of {patience} epochs reached at epoch {ep}.\n")
            break

    print("[DSMIL] Training finished successfully.", flush=True)


if __name__ == "__main__":
    main()
