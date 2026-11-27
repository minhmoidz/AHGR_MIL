"""
token_economy_bench.py — W8Yi Suite Paper 1: Token Economy

Evaluates how much of the WSI tile bag is actually needed for classification
by sweeping token budgets {5,10,20,50,100%} across multiple selection strategies.

Selection strategies:
  random         : uniform random selection
  uniform-spatial: evenly spaced grid on 2-D slide coordinates
  fps-coords     : farthest-point sampling (FPS) on slide coordinates
  kcenter-feat   : farthest-point sampling in feature space (k-center)
  hybrid         : density-stratified combination of spatial coverage +
                   feature diversity (proposed method)

Models:
  abmil          : Gated Attention MIL (Ilse 2018)
  transmil       : TransMIL (Shao 2021) with dynamic input projection

Usage:
  python token_economy_bench.py \\
      --cohort lung \\
      --fold 0 \\
      --strategy hybrid \\
      --budget 0.1 \\
      --model abmil \\
      --epochs 40 \\
      --seed 42

  Or run with --run_all to sweep all budgets × strategies.
"""

import os, sys, json, time, argparse, random, gc
# Prevent thread deadlocks in OpenMP/MKL under multi-user CPU load
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import h5py
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.cluster import MiniBatchKMeans

# ── scipy optional (bootstrap) ────────────────────────────────────────────────
try:
    from scipy.spatial.distance import cdist
except ImportError:
    cdist = None

PYTHON  = "/opt/anaconda3/envs/gmmamba/bin/python"
DATA_ROOT = "/home/minhtt/Gmmamba_ours/data"
SPLIT_ROOT = "/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits"

COHORT_CFG = {
    "lung": {
        "dirs": [
            os.path.join(DATA_ROOT, "TCGA-LUAD", "features"),
            os.path.join(DATA_ROOT, "TCGA-LUSC", "features"),
        ],
        "split_dir": os.path.join(SPLIT_ROOT, "TCGA-Lung"),   # merged LUAD+LUSC
        "n_classes": 2,
        "label_name": "LUAD=0 / LUSC=1",
    },
    "kidney": {
        "dirs": [
            os.path.join(DATA_ROOT, "TCGA-KICH", "features"),
            os.path.join(DATA_ROOT, "TCGA-KIRC", "features"),
            os.path.join(DATA_ROOT, "TCGA-KIRP", "features"),
        ],
        "split_dir": os.path.join(SPLIT_ROOT, "TCGA-Kidney"),
        "n_classes": 3,
        "label_name": "KICH=0 / KIRC=1 / KIRP=2",
    },
}

BUDGETS    = [0.05, 0.10, 0.20, 0.50, 1.00]
STRATEGIES = ["random", "uniform-spatial", "fps-coords", "kcenter-feat", "hybrid"]


# ─────────────────────────────────────────────────────────────────────────────
# Token Selection Algorithms
# ─────────────────────────────────────────────────────────────────────────────

def select_random(feats, coords, budget_n, rng):
    idx = rng.choice(len(feats), size=budget_n, replace=False)
    return np.sort(idx)

def select_uniform_spatial(feats, coords, budget_n, rng):
    """Grid-based spatial subsampling on slide coordinates."""
    if budget_n >= len(feats):
        return np.arange(len(feats))
    # Normalize coords to [0,1]
    c = coords.astype(np.float32)
    c_min, c_max = c.min(axis=0), c.max(axis=0)
    span = np.maximum(c_max - c_min, 1e-6)
    c_norm = (c - c_min) / span  # [N, 2]
    # Grid: divide [0,1]^2 into cells, pick one patch per cell closest to center
    grid = int(np.ceil(np.sqrt(budget_n)))
    selected = []
    for i in range(grid):
        for j in range(grid):
            if len(selected) >= budget_n:
                break
            cx, cy = (i + 0.5) / grid, (j + 0.5) / grid
            dist = np.sqrt((c_norm[:, 0] - cx)**2 + (c_norm[:, 1] - cy)**2)
            nearest = int(np.argmin(dist))
            if nearest not in selected:
                selected.append(nearest)
    # Fill remaining with random if grid had duplicates
    remaining = list(set(range(len(feats))) - set(selected))
    while len(selected) < budget_n and remaining:
        pick = rng.choice(remaining)
        selected.append(pick)
        remaining.remove(pick)
    return np.sort(np.array(selected[:budget_n]))

def _fps(pts, n, rng):
    """Farthest-Point Sampling in any feature space (optimized with dot product)."""
    N = len(pts)
    if n >= N:
        return np.arange(N)
    selected = [rng.randint(0, N)]
    dist_min = np.full(N, np.inf)
    pts_sq = np.sum(pts ** 2, axis=1)
    for _ in range(n - 1):
        last_idx = selected[-1]
        last = pts[last_idx]
        last_sq = pts_sq[last_idx]
        d = pts_sq - 2.0 * np.dot(pts, last) + last_sq
        d = np.maximum(d, 0.0)  # Handle minor floating point underflow
        dist_min = np.minimum(dist_min, d)
        selected.append(int(np.argmax(dist_min)))
    return np.sort(np.array(selected))

def select_fps_coords(feats, coords, budget_n, rng):
    """FPS on 2-D slide coordinates → spatial coverage."""
    return _fps(coords.astype(np.float32), budget_n, rng)

def select_kcenter_feat(feats, coords, budget_n, rng):
    """k-center (FPS) in 1536-D feature space → feature diversity."""
    # L2-normalize for cosine-like FPS
    f = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    return _fps(f, budget_n, rng)

def select_hybrid(feats, coords, budget_n, rng, n_density_bins=8):
    """
    Proposed: density-stratified joint spatial-coverage + feature-diversity.

    Steps:
      1. Bin tiles by local tissue density (k-means on coords → density proxy).
      2. Allocate budget proportionally to bin sizes.
      3. Within each bin, select by FPS in feature space.
    """
    if budget_n >= len(feats):
        return np.arange(len(feats))

    N = len(feats)
    n_bins = min(n_density_bins, N // 4 + 1)
    if n_bins < 2:
        # Fall back to kcenter-feat for very small bags
        return select_kcenter_feat(feats, coords, budget_n, rng)

    # Density bins via k-means on coordinates
    km = MiniBatchKMeans(n_clusters=n_bins, random_state=rng.randint(0, 99999), n_init=3)
    bin_labels = km.fit_predict(coords.astype(np.float32))

    # Budget allocation proportional to bin size
    counts = np.bincount(bin_labels, minlength=n_bins)
    alloc = np.maximum(1, np.round(counts / N * budget_n).astype(int))
    # Adjust to exactly budget_n
    diff = int(alloc.sum()) - budget_n
    if diff > 0:
        # Remove from largest bins
        for _ in range(diff):
            alloc[np.argmax(alloc)] -= 1
    elif diff < 0:
        for _ in range(-diff):
            alloc[np.argmin(alloc)] += 1

    f_norm = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8)
    selected = []
    for b in range(n_bins):
        bin_idx = np.where(bin_labels == b)[0]
        k = alloc[b]
        if k <= 0 or len(bin_idx) == 0:
            continue
        if k >= len(bin_idx):
            selected.extend(bin_idx.tolist())
        else:
            fps_local = _fps(f_norm[bin_idx], k, rng)
            selected.extend(bin_idx[fps_local].tolist())

    return np.sort(np.array(selected[:budget_n]))


SELECTOR_MAP = {
    "random":          select_random,
    "uniform-spatial": select_uniform_spatial,
    "fps-coords":      select_fps_coords,
    "kcenter-feat":    select_kcenter_feat,
    "hybrid":          select_hybrid,
}


# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

class ABMIL(nn.Module):
    """Gated-Attention MIL (Ilse 2018). Input: (1, N, D)."""
    def __init__(self, in_dim=1536, hidden_dim=512, attn_dim=128, n_classes=2, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attn_V = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh())
        self.attn_U = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(attn_dim, 1, bias=False)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        # x: (1, N, D) or (N, D)
        if x.dim() == 3:
            x = x.squeeze(0)          # (N, D)
        h = self.proj(x)               # (N, H)
        A = self.attn_w(self.attn_V(h) * self.attn_U(h))   # (N, 1)
        A = F.softmax(A.T, dim=-1)     # (1, N)
        z = A @ h                      # (1, H)
        logits = self.classifier(z)    # (1, C)
        return {
            "logits": logits,
            "Y_prob": F.softmax(logits, dim=-1),
            "Y_hat":  logits.argmax(dim=-1),
            "attn":   A.detach(),      # (1, N) — used for attention top-k baseline
        }


class TransMILModel(nn.Module):
    """Lightweight TransMIL with dynamic input projection. Input: (1, N, D)."""
    def __init__(self, in_dim=1536, hidden_dim=512, n_classes=2, dropout=0.25, n_heads=8, n_layers=2):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU())
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads,
            dim_feedforward=hidden_dim * 2, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, x):
        if x.dim() == 3 and x.shape[0] == 1:
            pass  # (1, N, D)
        elif x.dim() == 2:
            x = x.unsqueeze(0)
        h = self.proj(x)               # (1, N, H)
        cls = self.cls_token.expand(h.shape[0], -1, -1)  # (1, 1, H)
        h = torch.cat([cls, h], dim=1) # (1, N+1, H)
        h = self.encoder(h)            # (1, N+1, H)
        cls_out = self.norm(h[:, 0])   # (1, H)
        logits = self.classifier(cls_out)
        return {
            "logits": logits,
            "Y_prob": F.softmax(logits, dim=-1),
            "Y_hat":  logits.argmax(dim=-1),
        }


def build_model(model_name, in_dim, n_classes):
    if model_name == "abmil":
        return ABMIL(in_dim=in_dim, n_classes=n_classes)
    elif model_name == "transmil":
        return TransMILModel(in_dim=in_dim, n_classes=n_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class BudgetWSIDataset(Dataset):
    """
    Loads WSI features from H5 files; optionally applies token selection.
    `budget_ratio=1.0` → full bag (no selection).
    `strategy="none"` → no selection.
    """
    # Class-level RAM cache to share loaded features across datasets
    _ram_cache = {}

    def __init__(self, df, feat_dirs, split, budget_ratio=1.0,
                 strategy="none", seed=42, cohort="unknown"):
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.feat_dirs = feat_dirs  # list of directories to search
        self.budget_ratio = budget_ratio
        self.strategy = strategy
        self.selector = SELECTOR_MAP.get(strategy, None)
        self.rng = np.random.RandomState(seed)
        self.cohort = cohort
        self.seed = seed

        # Disk cache path setup
        self.cache_dir = None
        if self.selector is not None and self.budget_ratio < 1.0:
            self.cache_dir = f"/home/minhtt/Gmmamba_ours/results/p1_token_economy/cache/{self.cohort}/{self.strategy}_b{int(self.budget_ratio*100):03d}_s{self.seed}"
            os.makedirs(self.cache_dir, exist_ok=True)

        self.selected_indices = {}

    def _find_h5(self, slide_id):
        for d in self.feat_dirs:
            p = os.path.join(d, slide_id + ".h5")
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"H5 not found for {slide_id} in {self.feat_dirs}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        slide_id = row["slide_id"]
        h5_path = self._find_h5(slide_id)

        # Build RAM cache key
        cache_key = (slide_id, self.budget_ratio, self.strategy)
        if cache_key in self._ram_cache:
            feats = self._ram_cache[cache_key]
            # Return clone to prevent in-place modifications from affecting the cache
            if torch.is_tensor(feats):
                return feats.clone(), torch.tensor(int(row["label"]))
            else:
                return torch.from_numpy(feats).float(), torch.tensor(int(row["label"]))

        # Check if selection applies
        idx_sel = None
        if self.selector is not None and self.budget_ratio < 1.0:
            # Memory cache lookup
            if idx in self.selected_indices:
                idx_sel = self.selected_indices[idx]
            else:
                # Disk cache lookup
                cache_path = os.path.join(self.cache_dir, f"{slide_id}.npy")
                if os.path.exists(cache_path):
                    try:
                        idx_sel = np.load(cache_path)
                        self.selected_indices[idx] = idx_sel
                    except Exception:
                        idx_sel = None

                # Compute if not cached
                if idx_sel is None:
                    with h5py.File(h5_path, "r") as hf:
                        feats = hf["features"][:]
                        coords = hf["coords"][:]
                    if feats.ndim == 3:
                        feats  = feats[0]
                        coords = coords[0]
                    N = len(feats)
                    budget_n = max(1, min(N, int(np.ceil(N * self.budget_ratio))))
                    if budget_n < N:
                        idx_sel = self.selector(feats, coords, budget_n, self.rng)
                    else:
                        idx_sel = np.arange(N)

                    # Cache in memory and disk
                    self.selected_indices[idx] = idx_sel
                    try:
                        np.save(cache_path, idx_sel)
                    except Exception as e:
                        print(f"[P1] Failed to write cache to {cache_path}: {e}", flush=True)

        # Load features (sliced if applicable, otherwise fully)
        with h5py.File(h5_path, "r") as hf:
            ds = hf["features"]
            if idx_sel is not None:
                if ds.ndim == 3:
                    feats = ds[0, idx_sel]
                else:
                    feats = ds[idx_sel]
            else:
                feats = ds[:]
                if feats.ndim == 3:
                    feats = feats[0]

        # Store in class-level RAM cache
        self._ram_cache[cache_key] = feats

        return torch.from_numpy(feats).float(), torch.tensor(int(row["label"]))

    def get_bag_n(self, idx):
        row = self.df.iloc[idx]
        h5_path = self._find_h5(row["slide_id"])
        with h5py.File(h5_path, "r") as hf:
            return hf["features"].shape[-2]


# ─────────────────────────────────────────────────────────────────────────────
# Training / Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def collate_fn(batch):
    feats_list, labels = zip(*batch)
    return feats_list[0].unsqueeze(0), torch.stack(labels)

def evaluate(loader, model, device, n_classes):
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for feats, labels in loader:
            feats = feats.to(device)
            out = model(feats)
            prob = out["Y_prob"].cpu().numpy()[0]  # (C,)
            all_probs.append(prob)
            all_labels.append(int(labels[0]))
    labels_arr = np.array(all_labels)
    probs_arr  = np.array(all_probs)   # (N, C)
    preds_arr  = probs_arr.argmax(axis=1)

    if n_classes == 2:
        auc = roc_auc_score(labels_arr, probs_arr[:, 1]) if len(np.unique(labels_arr)) > 1 else 0.0
    else:
        auc = roc_auc_score(labels_arr, probs_arr, multi_class="ovr", average="macro") if len(np.unique(labels_arr)) > 1 else 0.0

    f1  = f1_score(labels_arr, preds_arr, average="macro", zero_division=0)
    acc = float(accuracy_score(labels_arr, preds_arr))
    return auc, f1, acc, labels_arr, probs_arr


def train_one_config(df, feat_dirs, n_classes, strategy, budget_ratio,
                     model_name, epochs, seed, device, output_dir, cohort="unknown"):
    os.makedirs(output_dir, exist_ok=True)
    seed_all(seed)

    train_ds = BudgetWSIDataset(df, feat_dirs, "train", budget_ratio, strategy, seed, cohort=cohort)
    val_ds   = BudgetWSIDataset(df, feat_dirs, "val",   1.0, "none",   seed, cohort=cohort)
    test_ds  = BudgetWSIDataset(df, feat_dirs, "test",  1.0, "none",   seed, cohort=cohort)

    # Detect feature dim from first sample
    feats0, _ = train_ds[0]
    in_dim = feats0.shape[-1]

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              num_workers=0, collate_fn=collate_fn, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                              num_workers=0, collate_fn=collate_fn, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=1, shuffle=False,
                              num_workers=0, collate_fn=collate_fn, pin_memory=True)

    model = build_model(model_name, in_dim, n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val_auc, best_test_metrics = 0.0, {}
    log_path = os.path.join(output_dir, "train.log")

    # ── Resource profiling setup ─────────────────────────────────────────────
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_train_start = time.time()

    with open(log_path, "w") as f:
        f.write(f"cohort={feat_dirs} strategy={strategy} budget={budget_ratio:.2f} "
                f"model={model_name} epochs={epochs} seed={seed}\n\n")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for feats, labels in train_loader:
            feats, labels = feats.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(feats)
            loss = criterion(out["logits"], labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        val_auc, val_f1, val_acc, _, _ = evaluate(val_loader, model, device, n_classes)
        log_line = (f"Epoch {epoch+1:03d}/{epochs} | loss={total_loss/len(train_loader):.4f} "
                    f"| val_auc={val_auc:.4f} | val_f1={val_f1:.4f}\n")
        print(log_line.strip(), flush=True)
        with open(log_path, "a") as f:
            f.write(log_line)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pth"))

    t_train_end = time.time()

    # ── Test evaluation ─────────────────────────────────────────────────────
    model.load_state_dict(torch.load(os.path.join(output_dir, "best_model.pth"),
                                     map_location=device))
    test_auc, test_f1, test_acc, labels_arr, probs_arr = evaluate(
        test_loader, model, device, n_classes)

    # ── Throughput profiling ────────────────────────────────────────────────
    model.eval()
    t_infer_start = time.time()
    with torch.no_grad():
        for feats, _ in test_loader:
            feats = feats.to(device)
            _ = model(feats)
    t_infer_end = time.time()
    infer_time  = t_infer_end - t_infer_start
    throughput  = len(test_ds) / infer_time  # slides/sec

    peak_mem_mb = 0
    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1e6

    # ── Save predictions ────────────────────────────────────────────────────
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    pred_df = test_df[["slide_id", "label"]].copy()
    for c in range(n_classes):
        pred_df[f"prob_{c}"] = probs_arr[:, c]
    pred_df["pred"] = probs_arr.argmax(axis=1)
    pred_df.to_csv(os.path.join(output_dir, "predictions.csv"), index=False)

    metrics = {
        "strategy":      strategy,
        "budget_ratio":  budget_ratio,
        "model":         model_name,
        "test_auc":      float(test_auc),
        "test_f1_macro": float(test_f1),
        "test_acc":      float(test_acc),
        "best_val_auc":  float(best_val_auc),
        "train_time_s":  float(t_train_end - t_train_start),
        "throughput_sps": float(throughput),
        "peak_mem_mb":   float(peak_mem_mb),
    }
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Clear training set RAM cache to prevent memory leaks/OOM
    keys_to_clear = [
        k for k in BudgetWSIDataset._ram_cache.keys()
        if not (k[1] == 1.0 and k[2] == "none")
    ]
    for k in keys_to_clear:
        del BudgetWSIDataset._ram_cache[k]
    gc.collect()

    print(f"\n[RESULT] strategy={strategy} budget={budget_ratio:.0%} model={model_name}")
    print(f"  test_auc={test_auc:.4f}  f1_macro={test_f1:.4f}  acc={test_acc:.4f}")
    print(f"  throughput={throughput:.2f} slides/s  peak_mem={peak_mem_mb:.0f} MB")
    return metrics



# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap Significance Test
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_auc_delta(labels, probs_a, probs_b, n_classes, n_boot=2000, seed=42):
    """Paired bootstrap test: is strategy A significantly better than random (B)?"""
    rng = np.random.RandomState(seed)
    N = len(labels)
    deltas = []
    for _ in range(n_boot):
        idx = rng.choice(N, size=N, replace=True)
        l_b, pa_b, pb_b = labels[idx], probs_a[idx], probs_b[idx]
        try:
            if n_classes == 2:
                auc_a = roc_auc_score(l_b, pa_b[:, 1])
                auc_b = roc_auc_score(l_b, pb_b[:, 1])
            else:
                auc_a = roc_auc_score(l_b, pa_b, multi_class="ovr", average="macro")
                auc_b = roc_auc_score(l_b, pb_b, multi_class="ovr", average="macro")
            deltas.append(auc_a - auc_b)
        except Exception:
            pass
    deltas = np.array(deltas)
    observed = deltas.mean()
    p_val = float(np.mean(deltas <= 0))  # one-sided: H1: A > B
    ci_lo, ci_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    return {"delta_auc": observed, "p_value": p_val, "ci_lo": ci_lo, "ci_hi": ci_hi}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="W8Yi Suite P1: Token Economy Benchmark")
    p.add_argument("--cohort",    required=True, choices=["lung", "kidney"])
    p.add_argument("--fold",      type=int, default=0)
    p.add_argument("--strategy",  default="hybrid", choices=STRATEGIES + ["all"])
    p.add_argument("--budget",    type=float, default=0.1,
                   help="Token budget ratio (0-1). Ignored when --run_all.")
    p.add_argument("--model",     default="abmil", choices=["abmil", "transmil", "all"])
    p.add_argument("--epochs",    type=int, default=40)
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument("--run_all",   action="store_true",
                   help="Sweep all budgets × strategies (ignores --budget & --strategy).")
    p.add_argument("--num_boot",  type=int, default=2000)
    p.add_argument("--output_dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = COHORT_CFG[args.cohort]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[P1] Cohort={args.cohort} | device={device}", flush=True)

    # ── Load split CSV ───────────────────────────────────────────────────────
    split_csv = os.path.join(cfg["split_dir"], f"fold_{args.fold}.csv")
    if not os.path.exists(split_csv):
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")
    df = pd.read_csv(split_csv)

    # For lung cohort: merge LUAD + LUSC label from manifest
    if args.cohort == "lung":
        # LUAD=0, LUSC=1 based on first barcode character approach (maintained by split gen)
        pass

    feat_dirs  = cfg["dirs"]
    n_classes  = cfg["n_classes"]

    if args.output_dir is None:
        base_out = f"/home/minhtt/Gmmamba_ours/results/p1_token_economy/{args.cohort}/fold_{args.fold}"
    else:
        base_out = args.output_dir

    # ── Determine what to run ────────────────────────────────────────────────
    if args.run_all:
        budgets    = BUDGETS
        strategies = STRATEGIES
        models     = ["abmil", "transmil"]
    else:
        budgets    = [args.budget]
        strategies = STRATEGIES if args.strategy == "all" else [args.strategy]
        models     = ["abmil", "transmil"] if args.model == "all" else [args.model]

    all_results = []

    for model_name in models:
        # ── Store full-bag (100%) predictions for baseline comparison ────────
        full_bag_preds = {}  # strategy → probs_arr

        for budget_ratio in budgets:
            for strategy in strategies:
                run_id = f"{model_name}_{strategy}_b{int(budget_ratio*100):03d}"
                out_dir = os.path.join(base_out, run_id)

                metrics_path = os.path.join(out_dir, "metrics.json")
                if os.path.exists(metrics_path):
                    try:
                        with open(metrics_path, "r") as f:
                            metrics = json.load(f)
                        metrics["fold"] = args.fold
                        all_results.append(metrics)
                        print(f"[P1] Skipping {run_id} (already completed).", flush=True)

                        # Cache full-bag predictions for significance testing
                        if budget_ratio == 1.0:
                            pred_df = pd.read_csv(os.path.join(out_dir, "predictions.csv"))
                            prob_cols = [c for c in pred_df.columns if c.startswith("prob_")]
                            full_bag_preds[strategy] = {
                                "labels": pred_df["label"].values,
                                "probs":  pred_df[prob_cols].values,
                            }
                        continue
                    except Exception as e:
                        print(f"[P1] Failed to load existing metrics from {metrics_path}, re-running. Error: {e}", flush=True)

                print(f"\n{'='*70}")
                print(f"[P1] Running: {run_id}")
                print(f"{'='*70}")

                metrics = train_one_config(
                    df, feat_dirs, n_classes, strategy, budget_ratio,
                    model_name, args.epochs, args.seed, device, out_dir, cohort=args.cohort
                )
                metrics["fold"] = args.fold
                all_results.append(metrics)

                # Cache full-bag predictions for significance testing
                if budget_ratio == 1.0:
                    pred_df = pd.read_csv(os.path.join(out_dir, "predictions.csv"))
                    prob_cols = [c for c in pred_df.columns if c.startswith("prob_")]
                    full_bag_preds[strategy] = {
                        "labels": pred_df["label"].values,
                        "probs":  pred_df[prob_cols].values,
                    }

    # ── Bootstrap significance tests ─────────────────────────────────────────
    sig_results = []
    random_preds = {}  # model → {budget → ...}

    for model_name in models:
        random_preds[model_name] = {}
        for budget_ratio in budgets:
            run_id  = f"{model_name}_random_b{int(budget_ratio*100):03d}"
            out_dir = os.path.join(base_out, run_id)
            pred_path = os.path.join(out_dir, "predictions.csv")
            if os.path.exists(pred_path):
                pred_df = pd.read_csv(pred_path)
                prob_cols = [c for c in pred_df.columns if c.startswith("prob_")]
                random_preds[model_name][budget_ratio] = {
                    "labels": pred_df["label"].values,
                    "probs":  pred_df[prob_cols].values,
                }

    for model_name in models:
        for budget_ratio in budgets:
            if budget_ratio == 1.0:
                continue
            rand_ref = random_preds.get(model_name, {}).get(budget_ratio)
            if rand_ref is None:
                continue
            for strategy in strategies:
                if strategy == "random":
                    continue
                run_id  = f"{model_name}_{strategy}_b{int(budget_ratio*100):03d}"
                out_dir = os.path.join(base_out, run_id)
                pred_path = os.path.join(out_dir, "predictions.csv")
                if not os.path.exists(pred_path):
                    continue
                pred_df = pd.read_csv(pred_path)
                prob_cols = [c for c in pred_df.columns if c.startswith("prob_")]
                labels_a = pred_df["label"].values
                probs_a  = pred_df[prob_cols].values
                labels_b = rand_ref["labels"]
                probs_b  = rand_ref["probs"]

                print(f"\n[Boot] {model_name} {strategy} vs random @ budget={budget_ratio:.0%}", flush=True)
                sig = bootstrap_auc_delta(
                    labels_a, probs_a, probs_b, n_classes, args.num_boot, args.seed
                )
                sig["model"]    = model_name
                sig["strategy"] = strategy
                sig["budget"]   = budget_ratio
                sig["fold"]     = args.fold
                print(f"  ΔAuROC={sig['delta_auc']:+.4f}  p={sig['p_value']:.4f} "
                      f"  CI=[{sig['ci_lo']:+.4f}, {sig['ci_hi']:+.4f}]", flush=True)
                sig_results.append(sig)

    # ── Save summary ─────────────────────────────────────────────────────────
    summary_dir = os.path.join(base_out, "summary")
    os.makedirs(summary_dir, exist_ok=True)

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(os.path.join(summary_dir, "all_results.csv"), index=False)

    if sig_results:
        sig_df = pd.DataFrame(sig_results)
        sig_df.to_csv(os.path.join(summary_dir, "significance_tests.csv"), index=False)

    # Print final table
    print("\n" + "="*80)
    print(f"[P1] SUMMARY: Cohort={args.cohort} Fold={args.fold}")
    print("="*80)
    if not results_df.empty:
        cols = ["model", "strategy", "budget_ratio", "test_auc", "test_f1_macro", "throughput_sps", "peak_mem_mb"]
        available = [c for c in cols if c in results_df.columns]
        print(results_df[available].to_string(index=False))

    # Write log to docs/logs
    log_out = f"/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/docs/logs/P1_{args.cohort}_fold{args.fold}.txt"
    with open(log_out, "w") as f:
        f.write(f"P1 Token Economy — cohort={args.cohort} fold={args.fold}\n\n")
        if not results_df.empty:
            f.write(results_df[available].to_string(index=False))
            f.write("\n\nSignificance Tests:\n")
        if sig_results:
            f.write(pd.DataFrame(sig_results).to_string(index=False))
    print(f"\n[P1] Log saved to {log_out}")


if __name__ == "__main__":
    main()
