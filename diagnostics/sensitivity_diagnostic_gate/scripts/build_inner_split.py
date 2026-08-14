#!/usr/bin/env python3
"""
build_inner_split.py — Construct the inner patient-level TRAIN/VALIDATION split.

Population : outer-train patients of each canonical outer fold (split in {'train','val'}).
Unit       : patient (patient_id).
Stratum    : class label (patient-level label, first slide label in that fold).
Ratio      : 80% inner-train / 20% inner-validation (patient-level), per fold.
Seed       : fixed 20260808 + fold (identical rule for all experiments).
Output     : inner_split_manifest.csv (outer_fold, patient_id, label, inner_role)
             INNER_SPLIT_SPEC.md
Outer-test patients are NEVER included (Q14 guard).
"""
from __future__ import annotations
import os, json, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
GATE = os.path.join(REPO, "diagnostics", "sensitivity_diagnostic_gate")
SPLITS = os.path.join(REPO, "splits", "canonical", "TCGA-Lung")
OUT_CSV = os.path.join(GATE, "inner_split_manifest.csv")
OUT_SPEC = os.path.join(GATE, "INNER_SPLIT_SPEC.md")

BASE_SEED = 20260808
TEST_FRAC = 0.20

rows, spec_rows = [], []
for f in range(5):
    df = pd.read_csv(os.path.join(SPLITS, f"fold_{f}.csv"))
    outer_train = df[df["split"].isin(["train", "val"])].copy()
    assert len(outer_train) > 0
    # patient-level table (label = first slide label)
    pat = outer_train.groupby("patient_id", as_index=False).agg(label=("label", "first"), n_slides=("slide_id", "count"))
    seed = BASE_SEED + f
    rng = np.random.default_rng(seed)
    # deterministic shuffle then stratified-ish split via train_test_split
    tr_idx, va_idx = train_test_split(
        np.arange(len(pat)), test_size=TEST_FRAC,
        stratify=pat["label"], random_state=seed,
    )
    tr_set = set(tr_idx.tolist()); va_set = set(va_idx.tolist())
    for i, r in pat.iterrows():
        role = "TRAIN" if i in tr_set else "VALIDATION"
        rows.append(dict(outer_fold=f, patient_id=r["patient_id"], label=int(r["label"]), inner_role=role, n_slides=int(r["n_slides"])))
    spec_rows.append(dict(
        outer_fold=f, outer_train_patients=len(pat), inner_train_patients=len(tr_idx),
        inner_val_patients=len(va_idx), val_frac=round(len(va_idx)/len(pat), 4),
        seed=seed, n_train_slides=int((outer_train.split=="train").sum()), n_val_slides=int((outer_train.split=="val").sum()),
    ))

man = pd.DataFrame(rows)
assert man.duplicated(["outer_fold", "patient_id"]).sum() == 0
man.to_csv(OUT_CSV, index=False)

# spec
lines = [
    "# INNER_SPLIT_SPEC — patient-level TRAIN/VALIDATION split (Sensitivity Diagnostic Gate)",
    "",
    "## Rule (fixed, preregistered, identical for all experiments)",
    "",
    "1. **Population**: outer-train patients of each canonical outer fold f (split in {'train','val'}).",
    "2. **Unit**: patient (patient_id). Slides inherit their patient's role.",
    "3. **Stratification**: class label (patient-level, first slide label in that fold).",
    "4. **Ratio**: 80% inner-train / 20% inner-validation (patient-level), per fold.",
    "5. **Seed**: `20260808 + fold`, identical rule for all experiments.",
    "6. **Tool**: `sklearn.model_selection.train_test_split` with `stratify=label`.",
    "",
    "## Per-fold sizes",
    "",
    "| outer_fold | outer_train_patients | inner_train | inner_validation | val_frac | seed | n_train_slides | n_val_slides |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for s in spec_rows:
    lines.append("| {outer_fold} | {outer_train_patients} | {inner_train_patients} | {inner_val_patients} | {val_frac} | {seed} | {n_train_slides} | {n_val_slides} |".format(**s))
lines += [
    "",
    "## Guards",
    "",
    "- Outer-test patients are never part of this manifest (verified below).",
    "- (outer_fold, patient_id) unique. Inner roles are exactly {TRAIN, VALIDATION}.",
]
# verify no outer-test patients leaked
test_patients = set()
for f in range(5):
    df = pd.read_csv(os.path.join(SPLITS, f"fold_{f}.csv"))
    test_patients |= set(df[df["split"]=="test"]["patient_id"].astype(str))
overlap = set(man["patient_id"].astype(str)) & test_patients
lines.append("- Outer-test/outer-train patient overlap: **%d** (%s)." % (len(overlap), "PASS" if len(overlap)==0 else "FAIL"))
with open(OUT_SPEC, "w") as fh:
    fh.write("\n".join(lines) + "\n")

print(man.groupby(["outer_fold","inner_role"]).size().to_string())
print("total outer-train patients:", len(man))
print("inner-val patients total:", int((man.inner_role=="VALIDATION").sum()))
print("written:", OUT_CSV)
