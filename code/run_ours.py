"""
Ours-GMMamba runner with AHGR (Adaptive Hard Group Reweighting).

Usage:
    python run_ours.py \
        --fold 0 \
        --split_csv ./splits/TCGA-ESCA/fold_0.csv \
        --feature_dir /path/to/features/TCGA-ESCA/features \
        --output_dir ./results/Ours-GMMamba/TCGA-ESCA/fold_0 \
        --n_classes 2 --epoch 100 --seed 42 \
        --use_hard_group_reweight \
        --reweight_alpha 0.5 --reweight_beta 0.3 \
        --reweight_min 0.5 --reweight_max 2.0 \
        --group_entropy_weight 0.01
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
from torch.optim.lr_scheduler import CosineAnnealingLR

current_dir = os.path.dirname(os.path.abspath(__file__))
# Insert current_dir at the front of sys.path so its subfolders (datasets, utils, models) can be imported
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
# Append the nested mamba package path to sys.path
mamba_pkg_dir = os.path.join(current_dir, 'mamba')
if mamba_pkg_dir not in sys.path:
    sys.path.append(mamba_pkg_dir)


from datasets.toloda_datasets import h5file_Dataset
from utils.createmode import create_model
from utils.utils import make_parse, calculate_metrics_two
from core_ours import train_function, val_function
from ours_models.AHGR_module import AHGRModule
from ours_models.cross_group_attention import CrossGroupAttention, CrossGroupAttentionWithCLS


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def convert_split_csv_to_gmmamba(split_csv_path, feature_dir, output_csv_path):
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
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def run_fold(args):
    seed_everything(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    gm_csv = os.path.join(args.output_dir, "gmmamba_split.csv")
    n_tr, n_val, n_te = convert_split_csv_to_gmmamba(args.split_csv, args.feature_dir, gm_csv)

    sample_files = [f for f in os.listdir(args.feature_dir) if f.endswith(".h5")]
    if not sample_files:
        raise FileNotFoundError(f"No .h5 files in {args.feature_dir}")
    with h5py.File(os.path.join(args.feature_dir, sample_files[0]), "r") as f:
        feature_dim = f["features"].shape[-1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = h5file_Dataset(gm_csv, args.feature_dir, "train")
    val_dataset = h5file_Dataset(gm_csv, args.feature_dir, "val")
    test_dataset = h5file_Dataset(gm_csv, args.feature_dir, "test")

    print(f"[Ours-GMMamba] Dataset: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}", flush=True)
    print(f"[Ours-GMMamba] feature_dim={feature_dim}, device={device}", flush=True)
    print(f"[Ours-GMMamba] AHGR enabled={args.use_hard_group_reweight}, alpha={args.reweight_alpha}, beta={args.reweight_beta}, gamma={args.group_entropy_weight}", flush=True)
    print(f"[Ours-GMMamba] CGA enabled={getattr(args, 'use_cross_group_attn', False)}", flush=True)
    print(f"[Ours-GMMamba] Calibration: label_smoothing={args.label_smoothing}, entropy_reg_weight={args.entropy_reg_weight}", flush=True)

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
        group_entropy_weight=args.group_entropy_weight,
        entropy_reg_weight=args.entropy_reg_weight,
        use_contrastive_reweight=getattr(args, 'use_contrastive_reweight', False),
        use_cross_group_attn=getattr(args, 'use_cross_group_attn', False),
        reweight_alpha=args.reweight_alpha,
        reweight_beta=args.reweight_beta,
        reweight_min=args.reweight_min,
        reweight_max=args.reweight_max,
    )

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=args.num_workers > 0,
                              prefetch_factor=2 if args.num_workers > 0 else None)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True,
                            persistent_workers=args.num_workers > 0,
                            prefetch_factor=2 if args.num_workers > 0 else None)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True,
                             persistent_workers=args.num_workers > 0,
                             prefetch_factor=2 if args.num_workers > 0 else None)

    basedmodel, classifymodel, memory, super_token_model = create_model(inner_args)

    if args.compile_model and hasattr(torch, 'compile'):
        basedmodel = torch.compile(basedmodel, mode='reduce-overhead')
        super_token_model = torch.compile(super_token_model, mode='reduce-overhead')

    ahgr_module = AHGRModule(
        embed_dim=512,
        n_classes=args.n_classes,
        alpha=args.reweight_alpha,
        beta=args.reweight_beta,
        w_min=args.reweight_min,
        w_max=args.reweight_max,
        temperature=args.reweight_temperature,
        enabled=args.use_hard_group_reweight,
    ).to(device)

    print(f"[Ours-GMMamba] AHGR module params: {sum(p.numel() for p in ahgr_module.parameters())}", flush=True)

    use_cga = getattr(args, 'use_cross_group_attn', False)
    use_cga_cls = getattr(args, 'use_cga_cls', False)
    cga_module = None
    if use_cga_cls:
        cga_module = CrossGroupAttentionWithCLS(embed_dim=512, num_heads=4, dropout=0.1).to(device)
    elif use_cga:
        cga_module = CrossGroupAttention(embed_dim=512, num_heads=4, dropout=0.1).to(device)
        
    if cga_module is not None:
        print(f"[Ours-GMMamba] CGA module params: {sum(p.numel() for p in cga_module.parameters())}", flush=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(device)
    optimizer = torch.optim.AdamW(
        list(basedmodel.parameters())
        + list(classifymodel.parameters())
        + list(super_token_model.parameters())
        + list(ahgr_module.parameters())
        + (list(cga_module.parameters()) if cga_module is not None else []),
        lr=1e-4, weight_decay=1e-5
    )

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epoch, eta_min=1e-6)

    best_state = {"epoch": -1, "val_auc": 0, "val_f1": 0,
                  "test_acc": 0, "test_auc": 0, "test_f1": 0}
    patience, counter = 20, 0

    log_path = os.path.join(args.output_dir, "train.log")
    with open(log_path, "w") as logf:
        logf.write(f"Ours-GMMamba (AHGR) {args.dataset} fold={args.fold} seed={args.seed}\n")
        logf.write(f"feature_dim={feature_dim}, n_classes={args.n_classes}\n")
        logf.write(f"train={n_tr}, val={n_val}, test={n_te}\n")
        logf.write(f"AHGR: enabled={args.use_hard_group_reweight}, alpha={args.reweight_alpha}, beta={args.reweight_beta}, gamma={args.group_entropy_weight}\n\n")

    if getattr(args, 'test_only', False):
        print("[Ours] Skipping training, jumping to test mode...", flush=True)
    else:
        for epoch in range(args.epoch):
            train_auc, train_acc, train_f1, _, _ = train_function(
                inner_args, basedmodel, super_token_model, classifymodel, memory,
                epoch, train_loader, device, criterion, optimizer,
                ahgr_module=ahgr_module, cga_module=cga_module
            )
            val_auc, val_acc, val_f1, _, _ = val_function(
                inner_args, basedmodel, super_token_model, classifymodel, memory,
                val_loader, device, epoch,
                ahgr_module=ahgr_module, cga_module=cga_module
            )

            log_line = f"[Ours] Epoch {epoch:03d}/{args.epoch} | val_acc={val_acc:.4f} | val_auc={val_auc:.4f} | val_f1={val_f1:.4f}\n"
            print(log_line.strip(), flush=True)
            with open(log_path, "a") as logf:
                logf.write(log_line)

            if epoch > 5 and val_auc > best_state["val_auc"]:
                counter = 0
                test_auc, test_acc, test_f1, _, _ = val_function(
                    inner_args, basedmodel, super_token_model, classifymodel, memory,
                    test_loader, device, epoch, currenttype="test",
                    ahgr_module=ahgr_module, cga_module=cga_module
                )
                best_state.update({
                    "epoch": epoch, "val_auc": val_auc, "val_f1": val_f1,
                    "test_acc": test_acc, "test_auc": test_auc, "test_f1": test_f1,
                })
                torch.save({
                    "basedmodel": basedmodel.state_dict(),
                    "super_token_model": super_token_model.state_dict(),
                    "classifymodel": classifymodel.state_dict(),
                    "ahgr_module": ahgr_module.state_dict(),
                    "cga_module": cga_module.state_dict() if cga_module is not None else None,
                    "epoch": epoch,
                }, os.path.join(args.output_dir, "best_model.pth"))
            elif epoch > 50:
                counter += 1

            scheduler.step()

            if counter >= patience and epoch > 50:
                print(f"[Ours] Early stop at epoch {epoch}", flush=True)
                break

    # Reload best checkpoint before prediction
    ckpt_path = os.path.join(args.output_dir, "best_model.pth")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device)
        basedmodel.load_state_dict(ckpt["basedmodel"])
        super_token_model.load_state_dict(ckpt["super_token_model"])
        classifymodel.load_state_dict(ckpt["classifymodel"])
        ahgr_module.load_state_dict(ckpt["ahgr_module"])
        if cga_module is not None and ckpt.get("cga_module") is not None:
            cga_module.load_state_dict(ckpt["cga_module"])
        print(f"[Ours] Reloaded best checkpoint from epoch {ckpt.get('epoch', '?')}", flush=True)
    else:
        print("[Ours] WARNING: best_model.pth not found, using last-epoch weights", flush=True)

    # Generate predictions.csv
    print("[Ours] Testing best checkpoint...", flush=True)
    basedmodel.eval()
    classifymodel.eval()
    super_token_model.eval()
    ahgr_module.eval()
    if cga_module is not None:
        cga_module.eval()

    split_df = pd.read_csv(args.split_csv)
    test_split = split_df[split_df["split"] == "test"].reset_index(drop=True)

    from datasets.pre_input_data import grouping
    import torch.nn.functional as F

    pred_rows = []
    with torch.no_grad():
        for _, row in test_split.iterrows():
            h5_path = None
            if "path" in row and pd.notna(row["path"]):
                p = row["path"]
                if os.path.exists(p):
                    h5_path = p
                elif os.path.exists(p + ".h5"):
                    h5_path = p + ".h5"
            if h5_path is None:
                h5_path = os.path.join(args.feature_dir, row["slide_id"] + ".h5")

            with h5py.File(h5_path, "r") as hf:
                features = torch.from_numpy(hf["features"][:]).float().to(device)
                coords = torch.from_numpy(hf["coords"][:]).to(device)

            grp = grouping(inner_args.num_subbags)
            feat_groups = grp.coords_grouping(coords, features)

            use_ctr = getattr(args, 'use_contrastive_reweight', False)
            all_h = [basedmodel(fg, first=True) for fg in feat_groups]
            cls_out = None
            if cga_module is not None:
                if hasattr(cga_module, 'cls_token'):
                    all_h, cls_out = cga_module(all_h)
                else:
                    all_h = cga_module(all_h)
            if use_ctr:
                h_stack = torch.cat([h.view(1, -1) for h in all_h], dim=0)
                h_mean = h_stack.mean(0, keepdim=True)
                h_n = F.normalize(h_stack, p=2, dim=-1)
                m_n = F.normalize(h_mean, p=2, dim=-1)
                sim = (h_n * m_n).sum(-1)
                H_norm = ((1 - sim) / 2).clamp(0, 1)
                w_alpha, w_beta = args.reweight_alpha, args.reweight_beta
                w = (1.0 + (w_alpha + w_beta) * H_norm - w_beta).clamp(args.reweight_min, args.reweight_max)
                all_h = [w[g].view(1, 1, 1) * all_h[g] for g in range(len(all_h))]
            elif ahgr_module is not None:
                all_h = [ahgr_module(h, return_logits=False) for h in all_h]
            for h in all_h:
                memory.msg_states.append(h)

            x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
            sf = super_token_model.stoken_forward(x)
            if cls_out is not None:
                sf = sf + cls_out
            res = classifymodel(sf)
            memory.clear_memory()

            prob = float(res["Y_prob"][0, 1].cpu())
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
    print(f"[Ours] Saved predictions to {pred_path}", flush=True)

    from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
    labels = pred_df["label"].values
    probs = pred_df["prob"].values
    preds = pred_df["pred"].values
    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "auc": float(roc_auc_score(labels, probs)),
        "f1": float(f1_score(labels, preds)),
    }
    print(f"[Ours] Test metrics: {metrics}", flush=True)

    metric_path = os.path.join(args.output_dir, "metrics.json")
    with open(metric_path, "w") as f:
        json.dump(metrics, f, indent=2)

    config = vars(args)
    config["feature_dim"] = feature_dim
    config["method"] = "Ours-GMMamba-AHGR"
    with open(os.path.join(args.output_dir, "config.yaml"), "w") as f:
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
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--compile_model", action="store_true",
                        help="Use torch.compile for faster GPU utilization (PyTorch 2.0+)")
    # AHGR arguments
    parser.add_argument("--use_hard_group_reweight", action="store_true",
                        help="Enable AHGR reweighting")
    parser.add_argument("--reweight_alpha", type=float, default=0.5,
                        help="Hard-group upweight magnitude")
    parser.add_argument("--reweight_beta", type=float, default=0.3,
                        help="Easy-group downweight magnitude")
    parser.add_argument("--reweight_min", type=float, default=0.5,
                        help="Minimum reweight scalar")
    parser.add_argument("--reweight_max", type=float, default=2.0,
                        help="Maximum reweight scalar")
    parser.add_argument("--reweight_temperature", type=float, default=1.0,
                        help="Softmax temperature for entropy computation")
    parser.add_argument("--group_entropy_weight", type=float, default=0.01,
                        help="Weight for group-level auxiliary loss (gamma)")
    parser.add_argument("--label_smoothing", type=float, default=0.1,
                        help="Label smoothing epsilon for CrossEntropyLoss (calibration)")
    parser.add_argument("--entropy_reg_weight", type=float, default=0.05,
                        help="Weight for classifier-level entropy regularization (lambda)")
    parser.add_argument("--use_contrastive_reweight", action="store_true",
                        help="Use cosine-distance-from-centroid reweighting (no phi, works on weak features)")
    parser.add_argument("--use_cross_group_attn", action="store_true",
                        help="Enable Cross-Group Attention between group representations before CSS")
    parser.add_argument("--use_cga_cls", action="store_true",
                        help="Enable Global CLS Token in Cross-Group Attention")
    parser.add_argument("--test_only", action="store_true",
                        help="Only run test loop using best_model.pth")
    args = parser.parse_args()
    run_fold(args)


if __name__ == "__main__":
    main()
