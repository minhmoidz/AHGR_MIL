import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)
from sklearn.preprocessing import label_binarize

try:
    from scipy.stats import norm as _norm
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False

# ──────────────────────────────────────────────────────────────────────────
# Calibration & Brier Metrics (supports binary and multiclass)
# ──────────────────────────────────────────────────────────────────────────

def compute_ece(y_true, probs, n_bins=15):
    """Expected Calibration Error (ECE) for both binary and multiclass.
    
    For binary classification: probs can be a 1D vector of positive probabilities
    or a 2D array of shape [N, 2].
    For multiclass: probs is a 2D array of shape [N, C].
    """
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    
    if probs.ndim == 2 and probs.shape[1] > 2:
        # Multiclass ECE
        confidences = probs.max(axis=1)
        preds = probs.argmax(axis=1)
        accuracies = (preds == y_true)
    else:
        # Binary ECE
        pos_probs = probs[:, 1] if (probs.ndim == 2 and probs.shape[1] == 2) else probs
        confidences = pos_probs
        accuracies = (y_true == 1).astype(float)
        
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = accuracies[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)
        
    return ece / n

def compute_brier(y_true, probs, n_classes=2):
    """Brier score generalized to multi-class and binary."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    
    if n_classes > 2:
        classes = list(range(n_classes))
        y_one_hot = label_binarize(y_true, classes=classes)
        return np.mean(np.sum((probs - y_one_hot) ** 2, axis=1))
    else:
        pos_probs = probs[:, 1] if (probs.ndim == 2 and probs.shape[1] == 2) else probs
        return brier_score_loss(y_true, pos_probs)

# ──────────────────────────────────────────────────────────────────────────
# Standard Evaluation Functions
# ──────────────────────────────────────────────────────────────────────────

def evaluate_predictions_df(df, n_classes=2):
    """Evaluate predictions dataframe containing 'label', optionally 'pred', 
    and probability columns ('prob' or 'prob_0', 'prob_1', ...).
    """
    y_true = df["label"].values
    
    prob_cols = [f"prob_{c}" for c in range(n_classes)]
    has_multiclass_cols = all(col in df.columns for col in prob_cols)
    
    if n_classes > 2 and has_multiclass_cols:
        probs_all = df[prob_cols].values
        preds = df["pred"].values if "pred" in df.columns else probs_all.argmax(axis=1)
        
        # Binarize labels for AUROC/AUPRC
        classes = list(range(n_classes))
        y_true_one_hot = label_binarize(y_true, classes=classes)
        
        auc = roc_auc_score(y_true_one_hot, probs_all, average='macro', multi_class='ovr')
        auprc = average_precision_score(y_true_one_hot, probs_all, average='macro')
        f1 = f1_score(y_true, preds, average='macro', zero_division=0)
        acc = accuracy_score(y_true, preds)
        precision = precision_score(y_true, preds, average='macro', zero_division=0)
        recall = recall_score(y_true, preds, average='macro', zero_division=0)
        ece = compute_ece(y_true, probs_all)
        brier = compute_brier(y_true, probs_all, n_classes)
    else:
        # Binary or fallback
        if "prob" in df.columns:
            pos_probs = df["prob"].values
        elif "prob_1" in df.columns:
            pos_probs = df["prob_1"].values
        else:
            # Try to find any column containing probability
            candidates = [c for c in df.columns if "prob" in c or "pred" in c]
            if len(candidates) > 0:
                pos_probs = df[candidates[0]].values
            else:
                raise ValueError("Could not locate probability column in predictions dataframe.")
                
        preds = df["pred"].values if "pred" in df.columns else (pos_probs >= 0.5).astype(int)
        
        auc = roc_auc_score(y_true, pos_probs)
        auprc = average_precision_score(y_true, pos_probs)
        f1 = f1_score(y_true, preds, zero_division=0)
        acc = accuracy_score(y_true, preds)
        precision = precision_score(y_true, preds, zero_division=0)
        recall = recall_score(y_true, preds, zero_division=0)
        ece = compute_ece(y_true, pos_probs)
        brier = compute_brier(y_true, pos_probs, n_classes=2)
        
    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "auc": auc,
        "auprc": auprc,
        "f1": f1,
        "ece": ece,
        "brier": brier
    }

# ──────────────────────────────────────────────────────────────────────────
# Statistical Significance Tests (Paired Bootstrap & DeLong)
# ──────────────────────────────────────────────────────────────────────────

def _is_mc(p):
    return p.ndim == 2 and p.shape[1] > 2

def auroc_metric(y, p):
    if _is_mc(p):
        yb = label_binarize(y, classes=list(range(p.shape[1])))
        return roc_auc_score(yb, p, average="macro", multi_class="ovr")
    pv = p[:, 1] if p.ndim == 2 else p
    return roc_auc_score(y, pv)

def auprc_metric(y, p):
    if _is_mc(p):
        yb = label_binarize(y, classes=list(range(p.shape[1])))
        return average_precision_score(yb, p, average="macro")
    pv = p[:, 1] if p.ndim == 2 else p
    return average_precision_score(y, pv)

def ece_metric(y, p):
    return compute_ece(y, p)

def brier_metric(y, p):
    n_classes = p.shape[1] if p.ndim == 2 else 2
    return compute_brier(y, p, n_classes)

METRICS = {
    "AUROC": auroc_metric,
    "AUPRC": auprc_metric,
    "ECE": ece_metric,
    "Brier": brier_metric
}

def paired_bootstrap(y, pA, pB, metric_name, n_boot=2000, seed=42):
    """Paired bootstrap significance test of metric(A) - metric(B)."""
    if metric_name not in METRICS:
        raise ValueError(f"Unknown metric {metric_name}. Supported: {list(METRICS.keys())}")
        
    metric_fn = METRICS[metric_name]
    y = np.asarray(y)
    pA = np.asarray(pA)
    pB = np.asarray(pB)
    
    n = len(y)
    rng = np.random.default_rng(seed)
    obs = metric_fn(y, pA) - metric_fn(y, pB)
    
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ys = y[idx]
        if len(np.unique(ys)) < 2:  # degenerate resample
            continue
        try:
            d = metric_fn(ys, pA[idx]) - metric_fn(ys, pB[idx])
        except Exception:
            continue
        deltas.append(d)
        
    deltas = np.asarray(deltas)
    if len(deltas) < 10:
        return obs, (np.nan, np.nan), np.nan
        
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # two-sided p-value: proportion of bootstrap deltas on the opposite side of 0
    p_val = 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    p_val = min(1.0, p_val)
    
    return obs, (lo, hi), p_val

def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2

def _fast_delong(preds_sorted, m):
    n = preds_sorted.shape[1] - m
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    k = preds_sorted.shape[0]
    tx, ty, tz = np.empty([k, m]), np.empty([k, n]), np.empty([k, m + n])
    for r in range(k):
        tx[r] = _midrank(pos[r])
        ty[r] = _midrank(neg[r])
        tz[r] = _midrank(preds_sorted[r])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    return aucs, cov

def delong_p(y, p1, p2):
    """Two-sided p-value for AUC(p1) vs AUC(p2) on the same binary labels."""
    y = np.asarray(y).astype(int)
    p1 = np.asarray(p1)
    p2 = np.asarray(p2)
    
    if set(np.unique(y).tolist()) != {0, 1}:
        return None
        
    order = (-y).argsort()  # positives first
    m = int(y.sum())
    preds = np.vstack((p1, p2))[:, order]
    aucs, cov = _fast_delong(preds, m)
    l = np.array([[1.0, -1.0]])
    var = float((l @ cov @ l.T).item())
    
    if var <= 0:
        return None
        
    z = abs(aucs[0] - aucs[1]) / np.sqrt(var)
    if _HAVE_SCIPY:
        return float(2 * _norm.sf(z))
        
    # fallback: erfc approximation
    import math
    return float(math.erfc(z / math.sqrt(2)))
