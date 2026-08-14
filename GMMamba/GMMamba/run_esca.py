"""
GMMamba runner for TCGA-ESCA.

Converts unified split CSV → GMMamba columnar CSV, then runs training.
Saves predictions.csv and metrics.json for the common evaluator.

Usage:
    python run_esca.py \
        --fold 0 \
        --split_csv /workspace/splits/TCGA-ESCA/fold_0.csv \
        --feature_dir /data/TCGA_FEATURES/TCGA-ESCA/TCGA-ESCA/features \
        --output_dir /workspace/results/GMMamba/TCGA-ESCA/fold_0 \
        --n_classes 2 --epoch 100 --seed 42
"""

import os
import sys
import json
import h5py
import yaml
import argparse
import random
import copy
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# GMMamba internal imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets.toloda_datasets import h5file_Dataset
from utils.createmode import create_model
from utils.core import train_function, val_function
from utils.utils import make_parse, calculate_metrics_two


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def convert_split_csv_to_gmmamba(split_csv_path, feature_dir, output_csv_path):
    """
    Convert unified CSV (slide_id, label, split, patient_id) to
    GMMamba columnar format (train, train_label, val, val_label, test, test_label).
    """
    df = pd.read_csv(split_csv_path)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    max_len = max(len(train_df), len(val_df), len(test_df))
    def get_path(row):
        if "path" in row and pd.notna(row["path"]):
            p = row["path"].replace(".h5", "")
            if os.path.exists(p + ".h5"):
                return p
        return row["slide_id"]

    out = pd.DataFrame(index=range(max_len))
    out["train"] = pd.Series(train_df.apply(get_path, axis=1).values)
    out["train_label"] = pd.Series(train_df["label"].values)
    out["val"] = pd.Series(val_df.apply(get_path, axis=1).values)
    out["val_label"] = pd.Series(val_df["label"].values)
    out["test"] = pd.Series(test_df.apply(get_path, axis=1).values)
    out["test_label"] = pd.Series(test_df["label"].values)

    os.makedirs(os.path.dirname(output_csv_path) or ".", exist_ok=True)
    out.to_csv(output_csv_path, index=False)
    return len(train_df), len(val_df), len(test_df)


class ArgsWrapper:
    """Wrap dict as args namespace."""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def run_fold(args):
    seed_everything(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    gm_csv = os.path.join(args.output_dir, "gmmamba_split.csv")
    n_tr, n_val, n_te = convert_split_csv_to_gmmamba(
        args.split_csv, args.feature_dir, gm_csv
    )

    # Auto-detect feature_dim
    import h5py
    sample_files = [f for f in os.listdir(args.feature_dir) if f.endswith(".h5")]
    if not sample_files:
        raise FileNotFoundError(f"No .h5 files in {args.feature_dir}")
    with h5py.File(os.path.join(args.feature_dir, sample_files[0]), "r") as f:
        feat_shape = f["features"].shape
        feature_dim = feat_shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = h5file_Dataset(gm_csv, args.feature_dir, "train")
    val_dataset = h5file_Dataset(gm_csv, args.feature_dir, "val")
    test_dataset = h5file_Dataset(gm_csv, args.feature_dir, "test")

    print(f"[GMMamba] Dataset sizes: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}", flush=True)
    print(f"[GMMamba] feature_dim={feature_dim}", flush=True)
    print(f"[GMMamba] Device: {device}", flush=True)

    inner_args = ArgsWrapper(
        in_chans=feature_dim,
        embed_dim=512,
        num_subbags=args.num_subbags,
        mask_ratio=args.mask_ratio,
        n_classes=args.n_classes,
        num_layers=1,
        mambamil_layer=1,
        mambamil_type="BiMamba",
        drop_out=0.25,
        epoch=args.epoch,
        seed=args.seed,
        save_dir=args.output_dir,
        attn="normal",
        h5=args.feature_dir,
        csv=gm_csv,
        flod=str(args.fold),
        arch=args.dataset,
        cls=True,
        num_msg=1,
        ape=True,
    )
    inner_args.save_dir = args.output_dir

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    basedmodel, classifymodel, memory, super_token_model = create_model(inner_args)
    print(f"[GMMamba] Model created: basedmodel, classifymodel, super_token_model", flush=True)

    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.AdamW(
        list(basedmodel.parameters())
        + list(classifymodel.parameters())
        + list(super_token_model.parameters()),
        lr=1e-4, weight_decay=1e-5
    )

    best_state = {"epoch": -1, "val_auc": 0, "val_f1": 0,
                  "test_acc": 0, "test_auc": 0, "test_f1": 0}
    patience, counter = 20, 0

    log_path = os.path.join(args.output_dir, "train.log")
    with open(log_path, "w") as logf:
        logf.write(f"GMMamba TCGA-ESCA fold={args.fold} seed={args.seed}\n")
        logf.write(f"feature_dim={feature_dim}, n_classes={args.n_classes}\n")
        logf.write(f"train={n_tr}, val={n_val}, test={n_te}\n\n")

    for epoch in range(args.epoch):
        train_auc, train_acc, train_f1, _, _ = train_function(
            inner_args, basedmodel, super_token_model, classifymodel, memory,
            epoch, train_loader, device, criterion, optimizer
        )
        val_auc, val_acc, val_f1, _, _ = val_function(
            inner_args, basedmodel, super_token_model, classifymodel, memory,
            val_loader, device, epoch
        )

        log_line = f"[GMMamba] Epoch {epoch:03d}/{args.epoch} | train_loss=0.0000 | val_acc={val_acc:.4f} | val_auc={val_auc:.4f} | val_f1={val_f1:.4f}\n"
        print(log_line.strip(), flush=True)
        with open(log_path, "a") as logf:
            logf.write(log_line)

        if epoch >= 15 and val_f1 + val_auc > best_state["val_f1"] + best_state["val_auc"]:
            counter = 0
            test_auc, test_acc, test_f1, _, _ = val_function(
                inner_args, basedmodel, super_token_model, classifymodel, memory,
                test_loader, device, epoch, currenttype="test"
            )
            best_state.update({
                "epoch": epoch, "val_auc": val_auc, "val_f1": val_f1,
                "test_acc": test_acc, "test_auc": test_auc, "test_f1": test_f1,
            })
            torch.save({
                "basedmodel": basedmodel.state_dict(),
                "super_token_model": super_token_model.state_dict(),
                "classifymodel": classifymodel.state_dict(),
                "epoch": epoch,
            }, os.path.join(args.output_dir, "best_model.pth"))
        else:
            counter += 1

        if counter >= patience and epoch > 50:
            print(f"Early stop at epoch {epoch}")
            break

    # ── Reload best checkpoint before prediction ─────────────────
    ckpt_path = os.path.join(args.output_dir, "best_model.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        basedmodel.load_state_dict(ckpt["basedmodel"])
        super_token_model.load_state_dict(ckpt["super_token_model"])
        classifymodel.load_state_dict(ckpt["classifymodel"])
        print(f"[GMMamba] Reloaded best checkpoint from epoch {ckpt.get('epoch', '?')}", flush=True)
    else:
        print("[GMMamba] WARNING: best_model.pth not found, using last-epoch weights", flush=True)

    # ── Generate predictions.csv from test set ────────────────
    print("[GMMamba] Testing best checkpoint...", flush=True)
    basedmodel.eval()
    classifymodel.eval()
    super_token_model.eval()

    split_df = pd.read_csv(args.split_csv)
    test_split = split_df[split_df["split"] == "test"].reset_index(drop=True)

    from datasets.pre_input_data import grouping
    import torch.nn.functional as F

    pred_rows = []
    with torch.no_grad():
        for _, row in test_split.iterrows():
            import h5py as _h5py
            if "path" in row and pd.notna(row["path"]) and os.path.exists(row["path"]):
                h5_path = row["path"]
            else:
                h5_path = os.path.join(args.feature_dir, row["slide_id"] + ".h5")
            
            with _h5py.File(h5_path, "r") as hf:
                features = torch.from_numpy(hf["features"][:]).float().to(device)
                coords = torch.from_numpy(hf["coords"][:]).to(device)

            grp = grouping(inner_args.num_subbags)
            feat_groups = grp.coords_grouping(coords, features)

            for fg in feat_groups:
                h = basedmodel(fg, first=True)
                memory.msg_states.append(h)

            x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
            sf = super_token_model.stoken_forward(x)
            res = classifymodel(sf)
            memory.clear_memory()

            prob = float(F.softmax(res["logits"], dim=1)[0, 1].cpu())
            pred = int(prob >= 0.5)
            pred_rows.append({
                "slide_id": row["slide_id"],
                "label": int(row["label"]),
                "prob": prob,
                "pred": pred,
                "fold": args.fold,
                "split": "test",
            })

    pred_df = pd.DataFrame(pred_rows)
    pred_path = os.path.join(args.output_dir, "predictions.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"[GMMamba] Saved predictions to {pred_path}", flush=True)

    # ── Compute and save metrics ──────────────────────────────
    from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
    labels = pred_df["label"].values
    probs = pred_df["prob"].values
    preds = pred_df["pred"].values
    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "auc": float(roc_auc_score(labels, probs)),
        "f1": float(f1_score(labels, preds)),
    }
    print(f"[GMMamba] Test: {metrics}", flush=True)
    metric_path = os.path.join(args.output_dir, "metrics.json")
    with open(metric_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[GMMamba] Saved metrics to {metric_path}", flush=True)

    # Save config
    config = vars(args)
    config["feature_dim"] = feature_dim
    config["mamba_backend"] = "native"
    config["native_mamba"] = True
    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
        import yaml
        yaml.dump(config, f)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--split_csv", required=True)
    parser.add_argument("--feature_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset", default="TCGA-ESCA")
    parser.add_argument("--n_classes", type=int, default=2)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_subbags", type=int, default=10)
    parser.add_argument("--mask_ratio", type=float, default=0.3)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()
    run_fold(args)


if __name__ == "__main__":
    main()
