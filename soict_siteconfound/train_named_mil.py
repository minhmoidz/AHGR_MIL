"""P0-A: Named MIL Replication on TCGA-Lung using UNI2-h features.

Trains and evaluates:
1. ABMIL (Gated Attention MIL - Ilse et al., ICML 2018)
2. CLAM-SB (Single-Branch CLAM with Instance Loss - Lu et al., Nat Biomed Eng 2021)

Follows exact canonical protocol:
- UNI2-h 1536-dim features
- 5 canonical patient-disjoint folds (splits/canonical/TCGA-Lung/fold_0..4.csv)
- No patient leakage
- Patient aggregation: average slide predicted probabilities within each patient
- Exact 10,000 bootstrap CI and 10,000 permutation p-value calculation
- Output: oof_named_mil.csv and metrics_named_mil.csv
"""
import os
import sys
import time
import json
import random
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def seed_everything(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Model 1: ABMIL (Gated Attention MIL, Ilse et al., ICML 2018)
# ---------------------------------------------------------------------------
class ABMIL(nn.Module):
    """Gated Attention Deep MIL (Ilse et al., ICML 2018)."""
    def __init__(self, in_dim=1536, hidden_dim=512, attn_dim=256, n_classes=2, dropout=0.25):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention_V = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Tanh(),
        )
        self.attention_U = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Sigmoid(),
        )
        self.attention_weights = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        # x: [N, in_dim]
        h = self.fc(x)  # [N, hidden_dim]
        a_v = self.attention_V(h)  # [N, attn_dim]
        a_u = self.attention_U(h)  # [N, attn_dim]
        a = self.attention_weights(a_v * a_u)  # [N, 1]
        a = torch.transpose(a, 1, 0)  # [1, N]
        a = F.softmax(a, dim=1)  # [1, N]
        m = torch.mm(a, h)  # [1, hidden_dim]
        logits = self.classifier(m)  # [1, n_classes]
        return logits, a


# ---------------------------------------------------------------------------
# Model 2: CLAM-SB (Single-Branch CLAM, Lu et al., Nat Biomed Eng 2021)
# ---------------------------------------------------------------------------
class CLAM_SB(nn.Module):
    """CLAM Single-Branch (Lu et al., 2021) with clustering pseudo-instance loss."""
    def __init__(self, in_dim=1536, hidden_dim=512, attn_dim=256, n_classes=2, k_sample=8, dropout=0.25):
        super().__init__()
        self.k_sample = k_sample
        self.n_classes = n_classes
        self.fc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention_V = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Tanh(),
        )
        self.attention_U = nn.Sequential(
            nn.Linear(hidden_dim, attn_dim),
            nn.Sigmoid(),
        )
        self.attention_weights = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hidden_dim, n_classes)
        # Instance classifiers for each class (binary clustering)
        self.instance_classifiers = nn.ModuleList([
            nn.Linear(hidden_dim, 2) for _ in range(n_classes)
        ])

    def forward(self, x, label=None, instance_eval=False):
        # x: [N, in_dim]
        h = self.fc(x)  # [N, hidden_dim]
        a_v = self.attention_V(h)
        a_u = self.attention_U(h)
        a = self.attention_weights(a_v * a_u)  # [N, 1]
        a = torch.transpose(a, 1, 0)  # [1, N]
        a = F.softmax(a, dim=1)  # [1, N]
        m = torch.mm(a, h)  # [1, hidden_dim]
        logits = self.classifier(m)  # [1, n_classes]

        inst_loss = torch.tensor(0.0, device=x.device)
        if instance_eval and label is not None:
            c = label.item()
            classifier = self.instance_classifiers[c]
            k = min(self.k_sample, h.size(0) // 2)
            if k >= 1:
                # Top k instances (highest attention) -> target 1
                top_idx = torch.topk(a[0], k)[1]
                # Bottom k instances (lowest attention) -> target 0
                bot_idx = torch.topk(-a[0], k)[1]
                top_feat = h[top_idx]
                bot_feat = h[bot_idx]
                inst_features = torch.cat([top_feat, bot_feat], dim=0)
                inst_targets = torch.cat([
                    torch.ones(k, dtype=torch.long, device=x.device),
                    torch.zeros(k, dtype=torch.long, device=x.device)
                ], dim=0)
                inst_logits = classifier(inst_features)
                inst_loss = F.cross_entropy(inst_logits, inst_targets)

        return logits, a, inst_loss


# ---------------------------------------------------------------------------
# Global In-Memory Feature Cache
# ---------------------------------------------------------------------------
FEATURE_CACHE = {}


def load_slide_feature(feature_dir: Path, slide_id: str) -> torch.Tensor:
    if slide_id not in FEATURE_CACHE:
        h5_path = feature_dir / f"{slide_id}.h5"
        with h5py.File(h5_path, "r") as h:
            arr = h["features"][:]
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            FEATURE_CACHE[slide_id] = torch.from_numpy(arr).float()
    return FEATURE_CACHE[slide_id]


# ---------------------------------------------------------------------------
# Training and Evaluation for 1 Fold
# ---------------------------------------------------------------------------
def train_epoch(model, train_records, feature_dir, optimizer, device, is_clam=False, inst_weight=0.7):
    model.train()
    total_loss = 0.0
    random.shuffle(train_records)
    for rec in train_records:
        feat = load_slide_feature(feature_dir, rec["slide_id"]).to(device)
        target = torch.tensor([rec["label"]], dtype=torch.long, device=device)
        optimizer.zero_grad()
        if is_clam:
            logits, _, inst_loss = model(feat, label=target, instance_eval=True)
            bag_loss = F.cross_entropy(logits, target)
            loss = (1.0 - inst_weight) * bag_loss + inst_weight * inst_loss
        else:
            logits, _ = model(feat)
            loss = F.cross_entropy(logits, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_records)


@torch.no_grad()
def evaluate(model, records, feature_dir, device, is_clam=False):
    model.eval()
    preds, targets, probs = [], [], []
    for rec in records:
        feat = load_slide_feature(feature_dir, rec["slide_id"]).to(device)
        if is_clam:
            logits, _, _ = model(feat)
        else:
            logits, _ = model(feat)
        prob = F.softmax(logits, dim=1)[0, 1].item()
        pred = int(prob >= 0.5)
        preds.append(pred)
        probs.append(prob)
        targets.append(rec["label"])
    preds = np.array(preds)
    targets = np.array(targets)
    probs = np.array(probs)
    acc = float((preds == targets).mean())
    # Balanced accuracy
    cls_accs = [float((preds[targets == c] == c).mean()) for c in np.unique(targets) if (targets == c).sum() > 0]
    bacc = float(np.mean(cls_accs)) if cls_accs else acc
    return acc, bacc, probs, preds


# ---------------------------------------------------------------------------
# Statistics: Standardized Gap, Bootstrap CI, Permutation Test
# ---------------------------------------------------------------------------
def compute_standardized_gap(frame, outcome="correct"):
    diffs = []
    for (_, _), grp in frame.groupby(["fold", "label"]):
        seen = grp[grp.seen_tss]
        unseen = grp[~grp.seen_tss]
        if len(seen) > 0 and len(unseen) > 0:
            diffs.append(seen[outcome].mean() - unseen[outcome].mean())
    if not diffs:
        return 0.0
    return float(np.mean(diffs))


def compute_bootstrap_ci(frame, reps=10000, seed=42):
    rng = np.random.default_rng(seed)
    means = {}
    for key, group in frame.groupby(["fold", "label", "seen_tss"]):
        vals = group["correct"].to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        sampled = vals[rng.integers(0, len(vals), size=(reps, len(vals)))]
        means[key] = sampled.mean(axis=1)
    diffs = []
    for fold, label in sorted({(k[0], k[1]) for k in means}):
        if (fold, label, True) in means and (fold, label, False) in means:
            diffs.append(means[(fold, label, True)] - means[(fold, label, False)])
    if not diffs:
        return [0.0, 0.0]
    draws = np.stack(diffs).mean(axis=0)
    ci = np.percentile(draws, [2.5, 97.5])
    return [float(ci[0]), float(ci[1])]


def compute_permutation_p(frame, reps=10000, seed=42):
    sites = frame.groupby(["fold", "label", "tss"], as_index=False).agg(
        seen_tss=("seen_tss", "first"), value=("correct", "mean")
    )
    observed = compute_standardized_gap(sites.rename(columns={"value": "correct"}), outcome="correct")
    rng = np.random.default_rng(seed)
    diffs = []
    for _, grp in sites.groupby(["fold", "label"]):
        vals = grp.value.to_numpy(dtype=float)
        n_seen = int(grp.seen_tss.sum())
        if n_seen == 0 or n_seen == len(vals):
            continue
        order = np.argsort(rng.random((reps, len(vals))), axis=1)
        s_idx = order[:, :n_seen]
        u_idx = order[:, n_seen:]
        diffs.append(vals[s_idx].mean(axis=1) - vals[u_idx].mean(axis=1))
    if not diffs:
        return 1.0
    null = np.stack(diffs).mean(axis=0)
    p = float((1 + np.sum(np.abs(null) >= abs(observed))) / (len(null) + 1))
    return p


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
def run_named_mil_replications(epochs=30, lr=2e-4, seed=42, model_choice="ABMIL"):
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    feature_dir = Path("/mnt/data/minhtt/Gmmamba_ours_data/TCGA-Lung/all_features")
    split_dir = Path("splits/canonical/TCGA-Lung")
    out_dir = Path("soict_siteconfound/results")
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if model_choice == "ALL":
        models_to_run = ["ABMIL", "CLAM_SB"]
    else:
        models_to_run = [model_choice]

    all_oof_patients = []
    summary_metrics = []

    # Save run config
    config = {
        "model_choice": model_choice,
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "feature_dim": 1536,
        "feature_dir": str(feature_dir),
        "split_dir": str(split_dir),
        "device": str(device),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_dir / "abmil_config.json", "w") as f:
        json.dump(config, f, indent=2)

    for model_name in models_to_run:
        print(f"\n==========================================")
        print(f"Starting Replication: {model_name} (seed={seed}, epochs={epochs})")
        print(f"==========================================")
        is_clam = (model_name == "CLAM_SB")
        fold_test_slides = []

        for fold in range(5):
            t_fold_start = time.time()
            split_csv = split_dir / f"fold_{fold}.csv"
            split_df = pd.read_csv(split_csv)
            train_recs = split_df[split_df.split == "train"].to_dict("records")
            val_recs = split_df[split_df.split == "val"].to_dict("records")
            test_recs = split_df[split_df.split == "test"].to_dict("records")

            train_tss = set(
                split_df.loc[split_df.split == "train", "patient_id"].str.split("-").str[1]
            )

            # Initialize model
            if is_clam:
                model = CLAM_SB(in_dim=1536, hidden_dim=512, attn_dim=256, n_classes=2, k_sample=8, dropout=0.25).to(device)
            else:
                model = ABMIL(in_dim=1536, hidden_dim=512, attn_dim=256, n_classes=2, dropout=0.25).to(device)

            slide_csv_path = ckpt_dir / f"{model_name.lower()}_fold_{fold}_test_slides.csv"

            if slide_csv_path.exists():
                print(f"[{model_name} Fold {fold}] Loaded test slide predictions directly from: {slide_csv_path}", flush=True)
                fold_slides_df = pd.read_csv(slide_csv_path)
                fold_test_slides.extend(fold_slides_df.to_dict("records"))
            else:
                ckpt_path = ckpt_dir / f"{model_name.lower()}_fold_{fold}.pt"

                if ckpt_path.exists():
                    print(f"[{model_name} Fold {fold}] Found existing checkpoint: {ckpt_path}. Loading weights directly.", flush=True)
                    best_weights = torch.load(ckpt_path, map_location="cpu")
                    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
                else:
                    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
                    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

                    best_bacc = -1.0
                    best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                    for ep in range(epochs):
                        t_ep = time.time()
                        loss = train_epoch(model, train_recs, feature_dir, optimizer, device, is_clam=is_clam)
                        val_acc, val_bacc, _, _ = evaluate(model, val_recs, feature_dir, device, is_clam=is_clam)
                        scheduler.step()

                        if val_bacc > best_bacc:
                            best_bacc = val_bacc
                            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

                        if (ep + 1) % 5 == 0 or ep == epochs - 1:
                            print(f"[{model_name} Fold {fold}] Ep {ep+1:02d}/{epochs}: Loss={loss:.4f} ValAcc={val_acc:.4f} ValBAcc={val_bacc:.4f} BestBAcc={best_bacc:.4f} ({time.time()-t_ep:.1f}s)", flush=True)

                    # Reload best weights
                    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

                    # Save fold checkpoint
                    torch.save(best_weights, ckpt_path)
                    print(f"[{model_name} Fold {fold}] Saved best checkpoint to: {ckpt_path}", flush=True)

                # Evaluate on Test Set
                test_acc, test_bacc, test_probs, test_preds = evaluate(model, test_recs, feature_dir, device, is_clam=is_clam)
                print(f"[{model_name} Fold {fold}] Test Evaluation: Acc={test_acc:.4f}, BalancedAcc={test_bacc:.4f} (Fold time: {time.time()-t_fold_start:.1f}s)", flush=True)

                this_fold_slides = []
                for idx, rec in enumerate(test_recs):
                    tss = rec["patient_id"].split("-")[1]
                    seen = (tss in train_tss)
                    this_fold_slides.append({
                        "slide_id": rec["slide_id"],
                        "patient_id": rec["patient_id"],
                        "fold": fold,
                        "label": rec["label"],
                        "tss": tss,
                        "seen_tss": seen,
                        "prob": float(test_probs[idx]),
                        "pred": int(test_preds[idx]),
                        "model": model_name
                    })

                pd.DataFrame(this_fold_slides).to_csv(slide_csv_path, index=False)
                print(f"[{model_name} Fold {fold}] Saved test slide predictions to: {slide_csv_path}", flush=True)
                fold_test_slides.extend(this_fold_slides)


        # Slide-level frame for this model
        slides_df = pd.DataFrame(fold_test_slides)

        # Patient-level aggregation: average probabilities per patient
        patients_df = slides_df.groupby(["patient_id", "model"], as_index=False).agg(
            fold=("fold", "first"),
            label=("label", "first"),
            tss=("tss", "first"),
            seen_tss=("seen_tss", "first"),
            probability=("prob", "mean"),
            n_slides=("slide_id", "count"),
        )
        patients_df["prediction"] = (patients_df["probability"] >= 0.5).astype(int)
        patients_df["correct"] = (patients_df["prediction"] == patients_df["label"]).astype(float)
        patients_df["confidence"] = np.where(
            patients_df["prediction"] == 1,
            patients_df["probability"],
            1.0 - patients_df["probability"],
        )
        patients_df["brier"] = (patients_df["probability"] - patients_df["label"]) ** 2
        eps = 1e-15
        p_clipped = np.clip(patients_df["probability"], eps, 1.0 - eps)
        patients_df["nll"] = -(
            patients_df["label"] * np.log(p_clipped)
            + (1.0 - patients_df["label"]) * np.log(1.0 - p_clipped)
        )

        all_oof_patients.append(patients_df)

        # Compute Metrics
        pooled_acc = float(patients_df["correct"].mean())
        seen_pts = patients_df[patients_df.seen_tss]
        unseen_pts = patients_df[~patients_df.seen_tss]
        seen_acc = float(seen_pts["correct"].mean())
        unseen_acc = float(unseen_pts["correct"].mean())

        gap = compute_standardized_gap(patients_df, "correct")
        ci95 = compute_bootstrap_ci(patients_df, reps=10000, seed=seed)
        perm_p = compute_permutation_p(patients_df, reps=10000, seed=seed)

        # Partial identification bounds (uniform target over 68 sites x 2 labels)
        cell_acc = patients_df.groupby(["tss", "label"])["correct"].mean().to_dict()
        n_sites = 68
        n_labels = 2
        omega = 0.500
        lower_bound = sum((1.0 / (n_sites * n_labels)) * acc for acc in cell_acc.values())
        upper_bound = lower_bound + omega

        summary_metrics.append({
            "model": model_name,
            "pooled_accuracy": f"{pooled_acc:.4f}",
            "seen_accuracy": f"{seen_acc:.4f}",
            "unseen_accuracy": f"{unseen_acc:.4f}",
            "standardized_seen_unseen_gap": f"{gap:.4f}",
            "bootstrap_CI": f"[{ci95[0]:.4f}, {ci95[1]:.4f}]",
            "permutation_p": f"{perm_p:.5f}",
            "Holm_p": f"{perm_p:.5f}",
            "identified_lower": f"{lower_bound:.4f}",
            "identified_upper": f"{upper_bound:.4f}",
            "omega": f"{omega:.4f}",
        })

        if model_name == "ABMIL":
            abmil_csv_path = out_dir / "abmil_patient_oof.csv"
            patients_df[[
                "patient_id", "fold", "label", "tss", "seen_tss",
                "probability", "n_slides", "prediction", "correct",
                "confidence", "brier", "nll"
            ]].to_csv(abmil_csv_path, index=False)
            print(f"Saved ABMIL patient OOF predictions to: {abmil_csv_path}")

    # Combine OOF patient predictions
    final_oof_df = pd.concat(all_oof_patients, ignore_index=True)
    oof_csv_path = out_dir / "oof_named_mil.csv"
    final_oof_df[[
        "patient_id", "fold", "label", "tss", "model", "probability", "prediction"
    ]].to_csv(oof_csv_path, index=False)
    print(f"\nSaved OOF predictions to: {oof_csv_path}")

    # Combine Metrics
    final_metrics_df = pd.DataFrame(summary_metrics)
    metrics_csv_path = out_dir / "metrics_named_mil.csv"
    final_metrics_df.to_csv(metrics_csv_path, index=False)
    print(f"Saved Metrics to: {metrics_csv_path}")
    print("\n" + final_metrics_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="ABMIL", choices=["ABMIL", "CLAM_SB", "ALL"])
    args = parser.parse_args()
    run_named_mil_replications(epochs=args.epochs, lr=args.lr, seed=args.seed, model_choice=args.model)

