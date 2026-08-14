# EXPERIMENT_REGISTRY.md — Experiment Registry (canonical + supportive + legacy)

> Single index of machines that produced results in this repo. Format per EXPERIMENT-REGISTRY
> contract (§ of `spec`). See `ARTIFACT_REGISTRY.md` for file-level artifacts, `CURRENT_RESEARCH_STATE.md`
> for the live summary.
>
> **Metric level:** column `patient_auc_{n}` = **PATIENT-LEVEL** AUC computed by
> `common_evaluator`/the fold predictions merged with split `patient_id`. Column `slide_auc_{n}`
> = slide-level AUC from `metrics.json`. **Always read patient-level first.**

Notation:
- ✅ = run complete and verified (best_model.pth + predictions.csv + metrics.json present & checksum-pinned for canonical)
- ◾ = started/aborted/incomplete (no final model or no metrics)
- ⚠ = quarantine/inval'd variant (see ARTIFACT_REGISTRY)

---

## A. Canonical runs — primary evidence

### A1. TCGA-Lung canonical — HIER (`hier_seed42_fold{f}`)
Dir `results/canonical/TCGA-Lung/`, split `splits/canonical/TCGA-Lung/`, features UNI2-h 1536-D, seed 42, ep 100, gate-15, joint val_auc+val_f1.

| id | fold | patient_auc | slide_auc | status | note |
|---|---|---|---|---|---|
| HIER | 0 | 0.9203 | 0.9261 | ✅ | |
| HIER | 1 | 0.9546 | 0.9578 | ✅ | |
| HIER | 2 | 0.9714 | 0.9627 | ✅ | |
| HIER | 3 | 0.8770 | 0.8829 | ✅ | |
| HIER | 4 | 0.9501 | 0.9585 | ✅ | |
| **HIER** | — | **0.9347±0.0364** | 0.9376 | ✅ all | Mean±std over folds 0–4 |

### A2. TCGA-Lung canonical — IER (`ier_seed42_fold{f}`)

| id | fold | patient_auc | slide_auc | status | note |
|---|---|---|---|---|---|
| IER | 0 | 0.9599 | 0.9647 | ✅ | |
| IER | 1 | 0.9373 | 0.9416 | ✅ | |
| IER | 2 | 0.9737 | 0.9523 | ✅ | |
| IER | 3 | 0.9046 | 0.9090 | ✅ | |
| IER | 4 | 0.9393 | 0.9474 | ✅ | |
| **IER** | — | 0.9429±0.0245 | — | ✅ all | |

### A3. TCGA-Lung canonical — HIER-IDENTITY control (`hier_identity_seed42_fold{f}`)

| id | fold | patient_auc | slide_auc | status | note |
|---|---|---|---|---|---|
| HIER-IDENTITY | 0 | 0.9382 | 0.9428 | ✅ | |
| HIER-IDENTITY | 1 | 0.9406 | 0.9447 | ✅ | |
| HIER-IDENTITY | 2 | 0.9726 | 0.9545 | ✅ | |
| HIER-IDENTITY | 3 | N/A | N/A | ◾ | checkpoint exists, **no metrics/predictions** (incomplete run) |
| HIER-IDENTITY | 4 | N/A | N/A | ◾ | **not present** (never run / aborted before writing) |

### A4. TCGA-Lung canonical — IER-BASELINE direct (fold-0 screen only)

See `results/sota_canonical/`. These are 30-epoch previews, **not** the fair protocol → **[screen]**.

### A5. TCGA-ESCA canonical — HIER (`results/canonical/TCGA-ESCA/hier_seed42_fold{f}`)

| id | fold | patient_auc | status | note |
|---|---|---|---|---|
| HIER-ESCA | 0 | 1.0000 | ✅ | |
| HIER-ESCA | 1 | 0.9286 | ✅ | |
| HIER-ESCA | 2 | 0.9454 | ✅ | |
| HIER-ESCA | 3 | 0.9017 | ✅ | |
| HIER-ESCA | 4 | 0.9386 | ✅ | |

---

## B. Experimental / ablations

| id | corpus | notes / where |
|---|---|---|
| `grace_*`, `uniform_ctrl`, `uniform_grace_identity_ctrl` | TCGA-Lung | GRACE-under-uniform / identity control ablations; see `results/canonical/…/provenance.yaml` (labels preserved on the runs). |
| CandidateA_Rebuild (`candidate_e_*`) | RCC | legacy alternate implementation, results under `results/_quarantine_20260807/`. |
| temperature scaling | — | see `diagnostics/calibration*` / `ReCAP`-style deferred (log). |
| oracle / routing-aux | TCGA-Lung | see §C and `ROUTING_ORACLE_AUDIT_V3.md`. |

---

## C. Legacy / obsolete — never quote

| id | where | why obsolete |
|---|---|---|
| 647-slide Lung corpus | `splits/SILL-Lung/` + `results/_quarantine_20260807/legacy_647_splits/` | annotation-correlated filter; positives 49%→61%. |
| pre-2026-07-29 candidate-e / old `sota` dirs | `results/_archive*/`, `results/sota_canonical/` | 30-epoch fold-0 screens, different split. |
| perl CV-648 `CANDIDATE` | `Candidate A` etc | old tree; quarantine. |
| `results/_quarantine_20260807/**` | all | quarantined during cleanup — do not use for claims. |

---

## Registry maintenance rules

1. Add a row for every new training run, with the fold + `patient_auc`/`slide_auc` filled from
   `results/canonical/…/metrics.json` and patient-level recompute (see `PROJECT_MAP`).
2. If a run was quarantined/moved, move its row to §C with a `quarantine` note (never delete).
3. Keep §A columns consistent with the numbering in `CANONICAL_PROTOCOL.md` (folds 0–4, patient primary).