"""run_candidate_e.py — Training Runner for Candidate E (Calibration-Constrained MIL Objective).

Usage:
    python Meta_Ours/run_candidate_e.py \
        --fold 0 \
        --split_csv /home/minhtt/Gmmamba_ours/splits/TCGA-ESCA/fold_0.csv \
        --feature_dir /home/minhtt/Gmmamba_ours/data/TCGA-ESCA/TCGA-ESCA/features \
        --output_dir /home/minhtt/Gmmamba_ours/results/CandidateE/TCGA-ESCA/fold_0 \
        --n_classes 2 --epoch 50 --seed 42 \
        --alpha_cal 0.1 --alpha_dis 0.05
"""

import os
import sys
import json
import h5py
import yaml
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path("/home/minhtt/Gmmamba_ours")
sys.path.insert(0, str(ROOT / "MambaMIL/MambaMIL"))
sys.path.insert(0, str(ROOT / "GMMamba/GMMamba"))
sys.path.insert(0, str(ROOT / "Meta_Ours"))

from datasets.toloda_datasets import h5file_Dataset
from datasets.pre_input_data import grouping
from utils.createmode import create_model
from utils.utils import calculate_metrics_two, save_checkpoint
from models.calibration_loss import CandidateELoss


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def convert_split_csv_to_gmmamba(split_csv_path, feature_dir, output_csv_path):
    df = pd.read_csv(split_csv_path)
    splits = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    max_len = max(len(v) for v in splits.values())

    def get_stem(row):
        if "path" in row and pd.notna(row["path"]):
            return os.path.basename(row["path"]).replace(".h5", "")
        return row["slide_id"]

    out = pd.DataFrame(index=range(max_len))
    for sp in ("train", "val", "test"):
        sub = splits[sp]
        out[sp] = pd.Series(sub.apply(get_stem, axis=1).values)
        out[f"{sp}_label"] = pd.Series(sub["label"].values)

    os.makedirs(os.path.dirname(output_csv_path) or ".", exist_ok=True)
    out.to_csv(output_csv_path, index=False)
    return len(splits["train"]), len(splits["val"]), len(splits["test"])


class ArgsWrapper:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def train_one_epoch(basedmodel, classifymodel, memory, super_token_model,
                    train_loader, optimizer, loss_fn, grp, device):
    basedmodel.train()
    classifymodel.train()
    super_token_model.train()

    total_loss = 0.0
    total_ce = 0.0
    total_cal = 0.0
    total_dis = 0.0
    n_samples = 0

    optimizer.zero_grad()
    for batch_idx, (coords, features, label, data_dir) in enumerate(train_loader):
        label = label.to(device)
        features = features.squeeze(0).to(device)
        coords = coords.squeeze(0).to(device)

        feat_groups = grp.coords_grouping(coords, features)

        for fg in feat_groups:
            h = basedmodel(fg, first=True)
            memory.msg_states.append(h)

        x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
        sf = super_token_model.stoken_forward(x)
        res = classifymodel(sf)
        memory.clear_memory()

        logits = res["logits"]
        loss_dict = loss_fn(logits, label)

        loss = loss_dict["total_loss"]
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()
        total_ce += loss_dict["ce_loss"].item()
        total_cal += loss_dict["cal_penalty"].item()
        total_dis += loss_dict["dis_loss"].item()
        n_samples += 1

    return {
        "loss": total_loss / max(1, n_samples),
        "ce_loss": total_ce / max(1, n_samples),
        "cal_penalty": total_cal / max(1, n_samples),
        "dis_loss": total_dis / max(1, n_samples),
    }


def evaluate(basedmodel, classifymodel, memory, super_token_model,
             val_loader, grp, device):
    basedmodel.eval()
    classifymodel.eval()
    super_token_model.eval()

    labels = []
    probs = []
    preds = []

    with torch.no_grad():
        for coords, features, label, data_dir in val_loader:
            lbl = label.item()
            features = features.squeeze(0).to(device)
            coords = coords.squeeze(0).to(device)

            feat_groups = grp.coords_grouping(coords, features)
            for fg in feat_groups:
                h = basedmodel(fg, first=True)
                memory.msg_states.append(h)

            x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
            sf = super_token_model.stoken_forward(x)
            res = classifymodel(sf)
            memory.clear_memory()

            prob = F.softmax(res["logits"], dim=1)[0, 1].item()
            pred = int(prob >= 0.5)

            labels.append(lbl)
            probs.append(prob)
            preds.append(pred)

    labels_np = np.array(labels)
    probs_np = np.array(probs)
    probs_2d = np.column_stack([1.0 - probs_np, probs_np])

    auc, acc, f1, prec, rec = calculate_metrics_two(labels_np, probs_2d)
    return {
        "auc": float(auc),
        "f1": float(f1),
        "acc": float(acc),
        "labels": labels_np,
        "probs": probs_np,
        "preds": preds,
    }


def main():
    parser = argparse.ArgumentParser(description="Candidate E Loss Training Runner")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--split_csv", type=str, required=True)
    parser.add_argument("--feature_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--n_classes", type=int, default=2)
    parser.add_argument("--epoch", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_subbags", type=int, default=10)
    parser.add_argument("--mask_ratio", type=float, default=0.3)
    parser.add_argument("--alpha_cal", type=float, default=0.1)
    parser.add_argument("--alpha_dis", type=float, default=0.05)
    args = parser.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    gm_csv = os.path.join(args.output_dir, "gmmamba_split.csv")
    n_tr, n_val, n_te = convert_split_csv_to_gmmamba(args.split_csv, args.feature_dir, gm_csv)

    sample_files = [f for f in os.listdir(args.feature_dir) if f.endswith(".h5")]
    with h5py.File(os.path.join(args.feature_dir, sample_files[0]), "r") as f:
        feature_dim = f["features"].shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Candidate E] Feature Dim={feature_dim}, Device={device}, Epochs={args.epoch}")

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
        arch="CandidateE",
        cls=True,
        num_msg=1,
        ape=True,
    )

    basedmodel, classifymodel, memory, super_token_model = create_model(inner_args)

    train_dataset = h5file_Dataset(gm_csv, args.feature_dir, "train")
    val_dataset = h5file_Dataset(gm_csv, args.feature_dir, "val")
    test_dataset = h5file_Dataset(gm_csv, args.feature_dir, "test")

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    grp = grouping(args.num_subbags)
    loss_fn = CandidateELoss(alpha_cal=args.alpha_cal, alpha_dis=args.alpha_dis)

    params = list(basedmodel.parameters()) + list(classifymodel.parameters()) + list(super_token_model.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)

    best_val_auc = 0.0
    best_test_res = {}

    for ep in range(1, args.epoch + 1):
        tr_metrics = train_one_epoch(basedmodel, classifymodel, memory, super_token_model,
                                     train_loader, optimizer, loss_fn, grp, device)
        val_res = evaluate(basedmodel, classifymodel, memory, super_token_model, val_loader, grp, device)
        test_res = evaluate(basedmodel, classifymodel, memory, super_token_model, test_loader, grp, device)

        if val_res["auc"] > best_val_auc:
            best_val_auc = val_res["auc"]
            best_test_res = test_res
            # Save predictions
            test_df = pd.DataFrame({
                "slide_id": [f"test_{i}" for i in range(len(test_res["probs"]))],
                "label": test_res["labels"],
                "prob": test_res["probs"],
                "pred": test_res["preds"],
            })
            test_df.to_csv(os.path.join(args.output_dir, "predictions.csv"), index=False)

        if ep % 1 == 0 or ep == args.epoch:
            print(f"Epoch {ep:02d}/{args.epoch:02d} | Train Loss: {tr_metrics['loss']:.4f} (CE: {tr_metrics['ce_loss']:.4f}, Cal: {tr_metrics['cal_penalty']:.4f}) | Val AUC: {val_res['auc']:.4f} | Test AUC: {test_res['auc']:.4f}", flush=True)

    metrics_res = {
        "best_val_auc": float(best_val_auc),
        "test_auc": float(best_test_res.get("auc", 0.0)),
        "test_acc": float(best_test_res.get("acc", 0.0)),
        "test_f1": float(best_test_res.get("f1", 0.0)),
    }
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics_res, f, indent=2)

    print(f"\n[Candidate E Completed] Best Val AUC: {best_val_auc:.4f}, Test AUC: {metrics_res['test_auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
