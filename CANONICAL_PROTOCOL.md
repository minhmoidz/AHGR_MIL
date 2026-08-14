# CANONICAL_PROTOCOL.md — Authoritative Evaluation Protocol

> **This document is the single source of truth for what counts as a valid result in this repo.**
> Read `PROJECT_MAP.md` first. If anything below disagrees with a script or README, this file wins
> unless a documented deviation is logged on the branch where that experiment truly ran.

---

## ⚠⚠ WARNING — DO NOT MIX SPLITS

```
DO NOT MIX RESULTS FROM  splits/TCGA-Lung/   (obsolete 647-slide filtered corpus)
                           WITH
                splits/canonical/TCGA-Lung/    (canonical 1043-slide corpus)
```

- The **647-slide split** (`splits/TCGA-Lung/`, also under `results/_quarantine_20260807/legacy_647_splits/`)
  filtered patients **in a label-correlated way**: it dropped 242 class-0 vs 84 class-1 slides,
  raising prevalence from 49% → 61%. Every AUC built on it (typically 0.97–0.98) is **not
  comparable** to canonical results and must not be quoted.
- Anything that used the 647 corpus is **[LEGACY]/[QUARANTINE]**, never for main claims.

---

## 1. Primary dataset & canonical split

| attribute | value |
|---|---|
| **PRIMARY DATASET** | TCGA-Lung (LUAD vs LUSC, diagnostic WSI) |
| **VALID SPLIT DIR** | `splits/canonical/TCGA-Lung/` |
| **VALID SIZE** (trainable slides) | **1043 slides / 946 patients** |
| **Class prior** | 531 / 512 (prevalence 49%) |
| **Patient stratification** | patient-stratified, no patient in >1 split of a fold |
| **CV** | **patient-stratified 5-fold** (folds 0–4) |
| **PRIMARY FEWTURES** | **UNI2-h, 1536-D**, patch 256 @20×, `data/TCGA-Lung/all_features/` |
| **CANONICAL SEED** | `42` |
| **SPLIT CHECKSUMS** | `splits/canonical/TCGA-Lung/CHECKSUMS.md5` (md5 verified before/after cleanup) |

[SUPPORTIVE DATASET] TCGA-ESCA (hier-only so far, folds 0–4). Not part of the main claims in
this protocol; treated as a secondary-supportive corpus.

## Canonical splits are frozen

`FROZEN 2026-07-30`. Changes require a new version dir (`canonical_v2/`) + a reason. Do not
regenerate. Verified hashes in `splits/canonical/TCGA-Lung/CHECKSUMS.md5` and
`audit/repository_cleanup/checksums_before.txt`/`checksums_after.txt`.

---

## 2. What the canonical models are

| name | definition | drop-dead flag |
|---|---|---|
| **BASELINE** | Immutable frozen `IMM` (BiMamba patch-encoding per KMeans group) + trainable `CSS` consumer + `ClassTransformerMIL` classifier. No IERPatch, no AHGR, no entropy router. | `--use_ier_patch off`, `--use_ahgr off` |
| **IER** | baseline + `IERPatch` (patch-level reviewers) added. | `--use_ier_patch` ON, `--use_ahgr off` |
| **HIER** | baseline + `IERPatch` + `AHGR` (group entropy router + reweight). | `--use_ier_patch --use_ahgr` |
| **HIER-IDENTITY** (control) | HIER but AHGR reweighting set to identity (identity control, keeping IER+AHGR aux supervision identical). | `--use_ier_patch --use_ahgr --ahgr_identity` |

(Implementation roots: `Meta_Ours/`. Model components map to `GMMamba/GMMamba/models/IMM.py`,
`CSS.py`, `IER_patch.py`, `AHGR_module.py` — see `docs/CODE_OWNERSHIP_MAP.md`.)

## Known config-value discrepancies (must-record)

- **argparse default `group_aux_gamma=0.1`**, while the canonical runs override `--group_aux_gamma 0.1`
  on the command line. The **actual executed** config is what provenance.yaml + config.yaml capture.
  See per-run `results/canonical/TCGA-<D>/<model>_seed42_fold<f>/config.yaml` — **that file is the
  source of truth**, not `argparse` default values.
- Same applies to `label_smoothing`: canonical = **0.0** (enforced by outcome/README); argparse
  default historically differed and must not be trusted. Parameter used in experiments: 0.0.

## 3. Training protocol (fixed, applied identically to every method)

| knob | canonical value |
|---|---|
| Epoch size (max) | 100 |
| Optimizer / LR schedule | warm-restart cosine (`t0=25, t_mult=2`), known from `Meta_Ours/run_ours.py` defaults; verified per-run in config.yaml |
| Number of groups | 10 (KMeans over coords / embeddings) |
| **label_smoothing** | **0.0** |
| **num_workers** | **0** |
| Model selection | **joint (`val_auc` + `val_f1`), gate epoch ≥ 15** (identical for all methods incl. baselines) |
| Checkpoint type | `best_model.pth` (selected via the joint gate); SWA off (`--use_swa false`) |
| Seed | 42 |

For the exact per-method command line, see each `results/canonical/.../provenance.yaml` → `command`,
or the runners `scripts/run_canonical_*.sh`.

## 4. Evaluation & aggregation rule

- **PRIMARY EVALUATION LEVEL: PATIENT-LEVEL.** Predict each slide, then aggregate by patient
  (mean of slide positive-class probability per patient) and compute patient-level metrics.
- Slide-level metrics are **secondary** and must be explicitly labeled `SLIDE_LEVEL` — never shown
  bare.
- Standard prediction schema: `slide_id, patient_id, label, prob, pred, fold, split`. Baselines
  that do not write `patient_id` get it injected from the split CSV via `common_evaluator.py`.
- Metrics: patient/slide `auc`, `acc`, `f1`, `brier`, `nll`; bootstrap CI at **patient** level.

## 5. Baseline definition & fair comparison invariant

- All methods (OURS + 6 external baselines) run under **the same protocol**: same splits, same
  features, same epochs (100), same seed (42), same model selection (joint gate-15), same
  patient-level evaluation — enforced by `scripts/run_fair_all.sh`.
- **GOLD reference**: any claim comparing OURS vs a baseline must use these canonical (or fair)
  runs, not older screens (e.g. `results/sota_canonical/*` are 30-epoch fold-0 previews only).

## 6. Canonical result surface (verified-to-exist as of cleanup)

| model | dataset | folds (best_model.pth present) |
|---|---|---|
| HIER | TCGA-Lung | 0–4 ✅ |
| IER | TCGA-Lung | 0–4 ✅ |
| HIER-IDENTITY | TCGA-Lung | 0–3 ✅ (fold 4 pending/aborted — see EXPERIMENT_REGISTRY) |
| HIER | TCGA-ESCA | 0–4 ✅ |
| baselines | TCGA-Lung | under `results/sota_canonical/*` (screen) — not primary |

## 7. Mandatory output schema & metric labels

- Predictions MUST include `patient_id` (or resolvable via split CSV). Metrics JSON must contain
  keys with explicit `slide_`/`patient_` prefix from `common_evaluator.py`. When reading any
  downstream table, **annotate the level** (e.g. `patient_auc=…`).

## 8. Invalid-for-claims (do not quote)

- `splits/SILL-Lung/…` legacy 647 corpus and any result under `results/_quarantine_20260807/`
- `ROUTING_ORACLE_AUDIT.md` (v1) — metric bug (see `ARTIFACT_REGISTRY.md`)
- Any analysis built from source/feature-dir mismatches flagged by replay-fidelity audit.
- Any `argparse-default` config that contradicts the recorded `config.yaml`.

---

*Revision log: created 2026-08-08 during `chore/repository-standardization-20260808`. Values
extracted from `results/canonical/TCGA-Lung/hier_seed42_fold0/{config,provenance}.yaml`, the
canonical split README, and `scripts/run_fair_all.sh`/`run_canonical_*.sh`.*