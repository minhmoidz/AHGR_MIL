#!/usr/bin/env python3
"""5-Fold Full Training Pipeline for Candidate E Loss (Calibration-Constrained MIL).

Runs 50-epoch cross-validation across all 5 folds of TCGA-ESCA (and TCGA-Lung),
saves prediction CSVs, computes out-of-fold pooled metrics (AUROC, AUPRC, Acc, ECE10, NLL, Brier),
and outputs reports/analyses/candidate_e_5fold_summary.tsv.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import h5py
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
sys.path.insert(0, str(ROOT / "reports/analyses"))

from datasets.pre_input_data import grouping
from datasets.toloda_datasets import h5file_Dataset
from models.calibration_loss import CandidateELoss
from utils.createmode import create_model
from utils.utils import calculate_metrics_two
from candidate_a_core import base_metrics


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

        del logits, loss_dict, loss, x, sf
        if batch_idx % 20 == 0:
            torch.cuda.empty_cache()

    return {
        "loss": total_loss / max(1, n_samples),
        "ce_loss": total_ce / max(1, n_samples),
        "cal_penalty": total_cal / max(1, n_samples),
        "ent_penalty": loss_dict["ent_penalty"].item() / max(1, n_samples) if "ent_penalty" in loss_dict else 0.0,
    }


def evaluate_split(basedmodel, classifymodel, memory, super_token_model,
                   loader, grp, device, split_df: pd.DataFrame):
    basedmodel.eval()
    classifymodel.eval()
    super_token_model.eval()

    rows = []
    with torch.no_grad():
        for idx, (coords, features, label, data_dir) in enumerate(loader):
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

            probs = F.softmax(res["logits"], dim=1)[0].cpu().numpy()
            pred = int(np.argmax(probs))
            slide_id = split_df.iloc[idx]["slide_id"] if "slide_id" in split_df.columns else f"slide_{idx}"

            rows.append({
                "slide_id": slide_id,
                "label": lbl,
                "probs": probs,
                "pred": pred,
            })

    res_df = pd.DataFrame(rows)
    probs_2d = np.stack(res_df["probs"].values)
    print(f"DEBUG: probs_2d.shape = {probs_2d.shape}")
    print(f"DEBUG: unique labels = {np.unique(res_df['label'].values)}")
    metrics = base_metrics(res_df["label"].values, probs_2d)
    return metrics, res_df


def train_single_fold(dataset_name: str, fold: int, epochs: int,
                      split_csv: Path, feature_dir: Path, out_dir: Path,
                      lr: float = 2e-4, lambda_ent: float = 0.1, lambda_margin: float = 1.0,
                      force_device: str | None = None) -> dict:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    seed_everything(42 + fold)
    out_dir.mkdir(parents=True, exist_ok=True)

    gm_csv = out_dir / "gmmamba_split.csv"
    convert_split_csv_to_gmmamba(split_csv, feature_dir, gm_csv)

    sample_files = [f for f in os.listdir(feature_dir) if f.endswith(".h5")]
    with h5py.File(feature_dir / sample_files[0], "r") as f:
        feature_dim = int(f["features"].shape[-1])

    if force_device:
        device = torch.device(force_device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- [{dataset_name} Fold {fold}] Feature Dim={feature_dim}, Device={device}, Epochs={epochs} ---", flush=True)

    inner_args = ArgsWrapper(
        in_chans=feature_dim,
        embed_dim=512,
        num_subbags=10,
        mask_ratio=0.3,
        n_classes=3 if dataset_name == "TCGA-RCC_Sample" else 2,
        num_layers=1,
        mambamil_layer=1,
        mambamil_type="BiMamba",
        drop_out=0.25,
        epoch=epochs,
        seed=42 + fold,
        save_dir=str(out_dir),
        attn="normal",
        h5=str(feature_dir),
        csv=str(gm_csv),
        flod=str(fold),
        arch="CandidateE",
        cls=True,
        num_msg=1,
        ape=True,
    )

    basedmodel, classifymodel, memory, super_token_model = create_model(inner_args)

    train_dataset = h5file_Dataset(str(gm_csv), str(feature_dir), "train")
    val_dataset = h5file_Dataset(str(gm_csv), str(feature_dir), "val")
    test_dataset = h5file_Dataset(str(gm_csv), str(feature_dir), "test")

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    split_df = pd.read_csv(split_csv)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)

    grp = grouping(10)
    loss_fn = CandidateELoss(lambda_ent=lambda_ent, lambda_margin=lambda_margin)

    params = list(basedmodel.parameters()) + list(classifymodel.parameters()) + list(super_token_model.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_auc = -1.0

    for ep in range(1, epochs + 1):
        tr_metrics = train_one_epoch(basedmodel, classifymodel, memory, super_token_model,
                                     train_loader, optimizer, loss_fn, grp, device)
        scheduler.step()

        val_metrics, _ = evaluate_split(basedmodel, classifymodel, memory, super_token_model,
                                        val_loader, grp, device, val_df)

        if val_metrics["auroc"] > best_val_auc:
            best_val_auc = val_metrics["auroc"]
            torch.save(basedmodel.state_dict(), out_dir / "basedmodel_best.pt")
            torch.save(classifymodel.state_dict(), out_dir / "classifymodel_best.pt")
            torch.save(super_token_model.state_dict(), out_dir / "supertoken_best.pt")

        if ep % 5 == 0 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs:02d} | Train Loss: {tr_metrics['loss']:.4f} (CE: {tr_metrics['ce_loss']:.4f}, Cal: {tr_metrics['cal_penalty']:.4f}) | Val AUROC: {val_metrics['auroc']:.4f}", flush=True)

    basedmodel.load_state_dict(torch.load(out_dir / "basedmodel_best.pt", weights_only=True))
    classifymodel.load_state_dict(torch.load(out_dir / "classifymodel_best.pt", weights_only=True))
    super_token_model.load_state_dict(torch.load(out_dir / "supertoken_best.pt", weights_only=True))

    test_metrics, test_pred_df = evaluate_split(basedmodel, classifymodel, memory, super_token_model,
                                                 test_loader, grp, device, test_df)
    test_pred_df["fold"] = fold
    test_pred_df.to_csv(out_dir / "predictions.csv", index=False)

    summary = {
        "dataset": dataset_name,
        "fold": fold,
        "best_val_auroc": best_val_auc,
        "test_auroc": test_metrics.get("auroc", 0.0),
        "test_auprc": test_metrics.get("auprc", 0.0),
        "test_accuracy": test_metrics.get("accuracy", 0.0),
        "test_macro_f1": test_metrics.get("macro_f1", 0.0),
        "test_ece10": test_metrics.get("ece10_toplabel", 0.0),
        "test_nll": test_metrics.get("nll", 0.0),
        "test_brier": test_metrics.get("brier", 0.0),
    }

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary, test_pred_df


def run_5folds(dataset_name: str, epochs: int = 30, force_device: str = None, lambda_ent: float = 0.1, lambda_margin: float = 1.0, run_name: str = "CandidateE") -> pd.DataFrame:
    print(f"\n==================================================================")
    print(f"  STARTING 5-FOLD CV TRAINING FOR CANDIDATE E ON {dataset_name}")
    print(f"==================================================================")

    fold_summaries = []
    test_dfs = []

    for fold in range(5):
        if dataset_name == "TCGA-ESCA":
            split_csv = ROOT / f"splits/TCGA-ESCA/fold_{fold}.csv"
            feature_dir = ROOT / "data/TCGA-ESCA/features"
            out_dir = ROOT / f"results/{run_name}/TCGA-ESCA/fold_{fold}"
        elif dataset_name == "TCGA-Lung":
            split_csv = ROOT / f"splits/TCGA-Lung/fold_{fold}.csv"
            feature_dir = ROOT / "data/TCGA-Lung/all_features"
            out_dir = ROOT / f"results/{run_name}/TCGA-Lung/fold_{fold}"
        elif dataset_name == "TCGA-RCC_Sample":
            split_csv = ROOT / f"splits/TCGA-RCC_Sample/fold_{fold}.csv"
            feature_dir = ROOT / "data/TCGA-RCC_Sample/all_features"
            out_dir = ROOT / f"results/{run_name}/TCGA-RCC_Sample/fold_{fold}"
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        metrics_file = out_dir / "metrics.json"
        preds_file = out_dir / "predictions.csv"
        if metrics_file.exists() and preds_file.exists():
            print(f"Skipping {dataset_name} fold {fold} as it already finished.", flush=True)
            import json
            with open(metrics_file, "r") as f:
                summary = json.load(f)
            test_df = pd.read_csv(preds_file)
            fold_summaries.append(summary)
            test_dfs.append(test_df)
            continue

        summary, test_df = train_single_fold(dataset_name, fold, epochs, split_csv, feature_dir, out_dir, force_device=force_device, lambda_ent=lambda_ent, lambda_margin=lambda_margin)
        fold_summaries.append(summary)
        test_dfs.append(test_df)

    fold_df = pd.DataFrame(fold_summaries)
    pooled_test_df = pd.concat(test_dfs, ignore_index=True)

    cat_labels = pooled_test_df["label"].values
    if "prob" in pooled_test_df.columns:
        cat_probs = np.column_stack([1.0 - pooled_test_df["prob"].values, pooled_test_df["prob"].values])
    elif "probs" in pooled_test_df.columns:
        parsed_probs = []
        import re
        for p in pooled_test_df["probs"].values:
            if isinstance(p, str):
                clean_str = re.sub(r'\s+', ',', p.strip('[]').strip())
                parsed_probs.append([float(x) for x in clean_str.split(',') if x])
            else:
                parsed_probs.append(p)
        cat_probs = np.stack(parsed_probs)
    else:
        raise ValueError("Neither prob nor probs found in test_df")
    
    pooled_metrics = base_metrics(cat_labels, cat_probs)

    print(f"\n=== 5-FOLD POOLED METRICS FOR CANDIDATE E ({dataset_name}) ===")
    print(f"  Accuracy: {pooled_metrics['accuracy']*100:.2f}%")
    print(f"  AUROC:    {pooled_metrics['auroc']:.4f}")
    print(f"  AUPRC:    {pooled_metrics['auprc']:.4f}")
    print(f"  ECE10:    {pooled_metrics['ece10_toplabel']:.4f}")
    print(f"  NLL:      {pooled_metrics['nll']:.4f}")
    print(f"  Brier:    {pooled_metrics['brier']:.4f}")

    return fold_df, pooled_metrics


def main():
    parser = argparse.ArgumentParser(description="Run 5-Fold Training for Candidate E")
    parser.add_argument("--epochs", type=int, default=30, help="Epochs per fold (default: 30)")
    parser.add_argument("--dataset", type=str, default="TCGA-ESCA", choices=["TCGA-ESCA", "TCGA-Lung", "TCGA-RCC_Sample", "both"])
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"])
    parser.add_argument("--run_name", type=str, default="CandidateE", help="Name of the run folder in results/")
    parser.add_argument("--lambda_ent", type=float, default=0.1, help="Weight for Entropy Penalty")
    parser.add_argument("--lambda_margin", type=float, default=1.0, help="Weight for Margin Penalty")
    args = parser.parse_args()

    if args.dataset == "both":
        datasets = ["TCGA-ESCA", "TCGA-Lung"]
    else:
        datasets = [args.dataset]

    all_fold_dfs = []
    for ds in datasets:
        fold_df, _ = run_5folds(ds, epochs=args.epochs, force_device=args.device, lambda_ent=args.lambda_ent, lambda_margin=args.lambda_margin, run_name=args.run_name)
        all_fold_dfs.append(fold_df)

    summary_df = pd.concat(all_fold_dfs, ignore_index=True)
    out_dir_path = ROOT / f"reports/analyses/{args.run_name}"
    out_dir_path.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir_path / f"{args.run_name}_{args.dataset}_5fold_summary.tsv"
    summary_df.to_csv(summary_path, sep="\t", index=False)
    print(f"\n[DONE] 5-Fold Summary written to {summary_path}")


if __name__ == "__main__":
    main()
