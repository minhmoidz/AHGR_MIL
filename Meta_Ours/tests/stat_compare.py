"""
stat_compare.py — P3 statistical validation (project kill-switch).

Compares HIER-MIL variants on the SAME patient-disjoint test slides using:
  1. Paired bootstrap (n=2000) of ΔAUROC, ΔAUPRC, ΔECE  → mean Δ, 95% CI, two-sided p
  2. DeLong test for ΔAUROC (binary only; multiclass falls back to bootstrap)

It pools the 5-fold out-of-fold TEST predictions (each slide tested once across
the partition) into one prediction set per model, aligns two models by slide_id,
and resamples slides with replacement.  Pairing = the same resampled slide
indices are applied to BOTH models, which is what makes the comparison valid
(it cancels per-slide difficulty).

Binary vs multiclass is auto-detected from predictions.csv columns:
  - prob_0, prob_1, ... prob_{C-1}  present and C>2  → multiclass (macro-OVR)
  - else                                              → binary, use 'prob' (P[class=1])

Usage (server, default P1 layout):
    python tests/stat_compare.py \
        --base_dir /home/minhtt/Gmmamba_ours/results/p1_baselines/TCGA-Lung \
        2>&1 | tee docs/logs/P3_stat_validation_NSCLC.txt

Custom pairs:
    python tests/stat_compare.py --base_dir ... \
        --pairs hier:baseline hier:ier ier:baseline

Output: a per-pair stats block + an automatic Plan A/B/C suggestion per the
roadmap §P3 gate table.  No training; reads existing predictions.csv only.
"""
from __future__ import annotations

import os
import sys
import argparse
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import label_binarize

try:
    from scipy.stats import norm as _norm
    _HAVE_SCIPY = True
except Exception:                       # pragma: no cover
    _HAVE_SCIPY = False


# ──────────────────────────────────────────────────────────────────────────
# Metrics (binary p = pos-prob vector; multiclass p = [n, C] matrix)
# ──────────────────────────────────────────────────────────────────────────
def _is_mc(p: np.ndarray) -> bool:
    return p.ndim == 2 and p.shape[1] > 2


def auroc(y, p):
    if _is_mc(p):
        yb = label_binarize(y, classes=list(range(p.shape[1])))
        return roc_auc_score(yb, p, average="macro", multi_class="ovr")
    pv = p[:, 1] if p.ndim == 2 else p
    return roc_auc_score(y, pv)


def auprc(y, p):
    if _is_mc(p):
        yb = label_binarize(y, classes=list(range(p.shape[1])))
        return average_precision_score(yb, p, average="macro")
    pv = p[:, 1] if p.ndim == 2 else p
    return average_precision_score(y, pv)


def ece(y, p, n_bins: int = 15):
    """Expected Calibration Error.  Binary: confidence = P(class 1).
    Multiclass: confidence = max prob, accuracy = (argmax == y)."""
    y = np.asarray(y)
    if _is_mc(p):
        conf = p.max(axis=1)
        correct = (p.argmax(axis=1) == y).astype(float)
    else:
        pv = p[:, 1] if p.ndim == 2 else p
        conf = pv
        correct = (y == 1).astype(float)  # acc in a bin = mean label for pos-prob bins
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e, n = 0.0, len(y)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        e += m.sum() * abs(correct[m].mean() - conf[m].mean())
    return e / n


METRICS = {"AUROC": auroc, "AUPRC": auprc, "ECE": ece}
# For ECE lower is better → a positive ΔECE (A−B) means A is WORSE.
LOWER_BETTER = {"ECE"}


# ──────────────────────────────────────────────────────────────────────────
# DeLong test (binary only) — fast algorithm (Sun & Xu, 2014)
# ──────────────────────────────────────────────────────────────────────────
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
    """preds_sorted: [2, n] with the m positive columns first."""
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
    if set(np.unique(y).tolist()) != {0, 1}:
        return None
    order = (-y).argsort()                       # positives first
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
    # fallback: erfc approximation of 2*(1-Φ(z))
    import math
    return float(math.erfc(z / math.sqrt(2)))


# ──────────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────────
def fold_dir(model, fold):
    return model if fold == 0 else f"{model}_fold{fold}"


def load_pooled(base_dir, model, folds):
    """Concatenate test predictions across folds → one df per model."""
    frames = []
    for f in folds:
        path = os.path.join(base_dir, fold_dir(model, f), "predictions.csv")
        if not os.path.exists(path):
            print(f"  [warn] missing: {path}")
            continue
        df = pd.read_csv(path)
        if "split" in df.columns:
            sub = df[df["split"] == "test"]
            df = sub if not sub.empty else df
        df = df.copy()
        df["_fold"] = f
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No predictions.csv found for model '{model}' in {base_dir}")
    return pd.concat(frames, ignore_index=True)


def extract_probs(df):
    """Return (prob_array, n_classes).  Binary → [n] pos-prob; MC → [n, C]."""
    prob_cols = sorted([c for c in df.columns if c.startswith("prob_")],
                       key=lambda c: int(c.split("_")[1]))
    if len(prob_cols) > 2:
        return df[prob_cols].values.astype(float), len(prob_cols)
    if "prob" in df.columns:
        return df["prob"].values.astype(float), 2
    if len(prob_cols) == 2:                       # binary stored as prob_0/prob_1
        return df[prob_cols[1]].values.astype(float), 2
    raise ValueError("No probability columns found (need 'prob' or 'prob_*').")


def align(dfA, dfB):
    """Align two models on shared slide_id; return (y, pA, pB)."""
    a = dfA.drop_duplicates("slide_id").set_index("slide_id")
    b = dfB.drop_duplicates("slide_id").set_index("slide_id")
    shared = a.index.intersection(b.index)
    if len(shared) == 0:
        raise ValueError("No shared slide_id between the two models.")
    a, b = a.loc[shared], b.loc[shared]
    if not np.array_equal(a["label"].values, b["label"].values):
        raise ValueError("Label mismatch on shared slides — splits differ between models.")
    y = a["label"].values.astype(int)
    pA, _ = extract_probs(a.reset_index())
    pB, _ = extract_probs(b.reset_index())
    return y, pA, pB, len(shared)


# ──────────────────────────────────────────────────────────────────────────
# Paired bootstrap
# ──────────────────────────────────────────────────────────────────────────
def paired_bootstrap(y, pA, pB, metric_fn, n_boot, rng):
    n = len(y)
    obs = metric_fn(y, pA) - metric_fn(y, pB)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ys = y[idx]
        if len(np.unique(ys)) < 2:                # degenerate resample
            continue
        try:
            d = metric_fn(ys, pA[idx]) - metric_fn(ys, pB[idx])
        except Exception:
            continue
        deltas.append(d)
    deltas = np.asarray(deltas)
    if len(deltas) < 10:
        return obs, (np.nan, np.nan), np.nan, len(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # two-sided p: proportion of bootstrap deltas on the opposite side of 0
    p = 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    p = min(1.0, p)
    return obs, (lo, hi), p, len(deltas)


def sig(p):
    if p is None or np.isnan(p):
        return "n/a"
    if p < 0.001:
        return "*** p<0.001"
    if p < 0.01:
        return f"**  p={p:.4f}"
    if p < 0.05:
        return f"*   p={p:.4f}"
    return f"n.s.(p={p:.3f})"


# ──────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="P3 statistical validation for HIER-MIL")
    ap.add_argument("--base_dir", required=True,
                    help="Dir holding {model}/ (fold0) and {model}_fold{1..4}/ predictions.csv")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--pairs", nargs="+",
                    default=["hier:baseline", "hier:ier", "ier:baseline"],
                    help="A:B pairs; reports metric(A) - metric(B)")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    print("=" * 72)
    print("HIER-MIL P3 — Statistical Validation (paired bootstrap + DeLong)")
    print("=" * 72)
    print(f"base_dir : {args.base_dir}")
    print(f"folds    : {args.folds}   n_boot: {args.n_boot}   seed: {args.seed}")
    if not _HAVE_SCIPY:
        print("[warn] scipy not found → DeLong p uses erfc fallback")
    print()

    # cache pooled predictions per model
    cache = {}

    def get(model):
        if model not in cache:
            cache[model] = load_pooled(args.base_dir, model, args.folds)
        return cache[model]

    verdict = {}    # (A,B) -> {metric: (obs, p)}

    for pair in args.pairs:
        A, B = pair.split(":")
        print("─" * 72)
        print(f"PAIR:  {A.upper()}  −  {B.upper()}   (positive Δ favours {A.upper()})")
        try:
            y, pA, pB, n = align(get(A), get(B))
        except Exception as e:
            print(f"  [skip] {e}")
            continue
        print(f"  shared test slides: {n}   classes: {'multi' if _is_mc(pA) else 'binary'}")
        print(f"  {'metric':<7} {'Δ(A−B)':>10} {'95% CI':>22}   significance")
        verdict[(A, B)] = {}
        for name, fn in METRICS.items():
            obs, (lo, hi), p, nb = paired_bootstrap(y, pA, pB, fn, args.n_boot, rng)
            note = "  (lower=better)" if name in LOWER_BETTER else ""
            ci = f"[{lo:+.4f}, {hi:+.4f}]" if not np.isnan(lo) else "[n/a]"
            print(f"  {name:<7} {obs:>+10.4f} {ci:>22}   {sig(p)}{note}")
            verdict[(A, B)][name] = (obs, p)
        # DeLong for AUROC (binary only)
        if not _is_mc(pA):
            dp = delong_p(y, (pA[:, 1] if pA.ndim == 2 else pA),
                             (pB[:, 1] if pB.ndim == 2 else pB))
            print(f"  AUROC DeLong test: {sig(dp)}")
            verdict[(A, B)]["AUROC_delong"] = dp
        print()

    # ── automatic Plan A/B/C suggestion (roadmap §P3) ──────────────────────
    print("=" * 72)
    print("ROADMAP §P3 VERDICT")
    print("=" * 72)

    def auroc_sig(a, b):
        v = verdict.get((a, b), {})
        p = v.get("AUROC_delong")
        if p is None:
            p = v.get("AUROC", (None, None))[1]
        obs = v.get("AUROC", (None, None))[0]
        return obs, p

    hb_obs, hb_p = auroc_sig("hier", "baseline")
    hi_obs, hi_p = auroc_sig("hier", "ier")
    ib_obs, ib_p = auroc_sig("ier", "baseline")

    def better(obs, p):
        return (obs is not None and obs > 0 and p is not None and not np.isnan(p) and p < 0.05)

    # ECE improvement of HIER or IER over baseline (negative Δ = better)
    def ece_better(a, b):
        v = verdict.get((a, b), {})
        if "ECE" not in v:
            return False
        obs, p = v["ECE"]
        return obs < 0 and p is not None and not np.isnan(p) and p < 0.05

    hier_beats_base = better(hb_obs, hb_p)
    hier_beats_ier = better(hi_obs, hi_p)
    ier_beats_base = better(ib_obs, ib_p)
    calib_win = ece_better("hier", "baseline") or ece_better("ier", "baseline")

    if hier_beats_base and hier_beats_ier:
        plan = ("A  — STRONG: two-level routing justified "
                "(HIER > baseline AND HIER > IER, both p<0.05). Proceed to P4 confidently.")
    elif hier_beats_base and not hier_beats_ier:
        plan = ("B  — PARTIAL: IER is the contribution; AHGR/group level redundant "
                "(HIER > baseline p<0.05 BUT HIER ≈ IER). Reframe as single-level IER paper, "
                "keep AHGR as ablation. Proceed to P4.")
    elif (not hier_beats_base) and calib_win:
        plan = ("C  — PIVOT: AUROC gain not significant, but calibration (ECE) is. "
                "Lead with calibration/robustness (fallback §F.3). Proceed to P4 measuring "
                "calibration as the primary axis.")
    elif (not hier_beats_base) and (not ier_beats_base) and (not calib_win):
        plan = ("KILL (§K.1) — no significant signal on AUROC or ECE. STOP before P4. "
                "Diagnose: dead entropy head (check pH diversifies, plan W5), clamp too tight, "
                "or γ too small. Run a fold-0 diagnostic sprint, do NOT spend multi-dataset compute.")
    else:
        plan = ("MIXED — IER beats baseline but HIER does not, or signals are partial. "
                "Most likely Plan B (single-level IER). Inspect the table above and decide "
                "A vs B vs C explicitly before P4.")

    print(f"  HIER vs baseline AUROC: Δ={hb_obs}  {sig(hb_p)}")
    print(f"  HIER vs IER      AUROC: Δ={hi_obs}  {sig(hi_p)}")
    print(f"  IER  vs baseline AUROC: Δ={ib_obs}  {sig(ib_p)}")
    print(f"  Calibration win over baseline (ECE, p<0.05): {calib_win}")
    print()
    print(f"  >>> SUGGESTED PLAN: {plan}")
    print()
    print("  NOTE: this is a mechanical suggestion. Confirm against the full table and")
    print("  roadmap §F before committing the paper narrative. Never write Plan A claims")
    print("  on Plan B evidence.")
    print("=" * 72)


if __name__ == "__main__":
    main()
