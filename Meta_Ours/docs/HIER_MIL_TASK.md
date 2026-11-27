# HIER-MIL 5-Fold Cross-Validation Tracking Checklist

Track execution progress of the 5-fold cross-validation benchmarks for the HIER-MIL project on the TCGA-Lung (LUAD vs LUSC) dataset.

## [x] Phase 0: Setup and Verification (P0-V)
- [x] Create symbolic links for `CSS.py`, `IMM.py`, and `classmodel.py` in `Meta_Ours/models/`
- [x] Rename split CSV path columns to `path_old` to trigger slide_id dynamic lookup fallback
- [x] P0-V.3: Real H5 Shape Verification (`verify_h5_shapes.py` passed shape checks)
- [x] P0-V.4b: 4-Mode 1-Epoch Server Smoke Run (Baseline, +AHGR, +IER, +HIER all passed)
- [x] P0-V.5: Backward Compatibility confirmed

## [x] Phase 1: 5-Fold Cross-Validation (TCGA-Lung LUAD vs LUSC)
- [x] **Fold 0 Full Training (100 Epochs)**
    - [x] Baseline model (`baseline/metrics.json` recorded)
    - [x] +AHGR model (`ahgr/metrics.json` recorded)
    - [x] +IER model (`ier/metrics.json` recorded)
    - [x] +HIER model (`hier/metrics.json` recorded)
    - [x] Extended metrics evaluated and logged in Project Plan §6.3

- [x] **Fold 1 Full Training (100 Epochs)**
    - [x] Baseline model (`baseline_fold1/metrics.json` recorded)
    - [x] +AHGR model (`ahgr_fold1/metrics.json` recorded)
    - [x] +IER model (`ier_fold1/metrics.json` recorded)
    - [x] +HIER model (`hier_fold1/metrics.json` recorded)
    - [x] Extended metrics evaluated and logged in Project Plan §6.3

- [x] **Fold 2 Full Training (100 Epochs)**
    - [x] Baseline model (`baseline_fold2/metrics.json` recorded)
    - [x] +AHGR model (`ahgr_fold2/metrics.json` recorded)
    - [x] +IER model (`ier_fold2/metrics.json` recorded)
    - [x] +HIER model (`hier_fold2/metrics.json` recorded)
    - [x] Extended metrics evaluated and logged in Project Plan §6.3

- [x] **Fold 3 Full Training (100 Epochs)**
    - [x] Baseline model (`baseline_fold3/metrics.json` recorded)
    - [x] +AHGR model (`ahgr_fold3/metrics.json` recorded)
    - [x] +IER model (`ier_fold3/metrics.json` recorded)
    - [x] +HIER model (`hier_fold3/metrics.json` recorded)
    - [x] Extended metrics evaluated and logged in Project Plan §6.3

- [x] **Fold 4 Full Training (100 Epochs)**
    - [x] Baseline model (`baseline_fold4/metrics.json` recorded)
    - [x] +AHGR model (`ahgr_fold4/metrics.json` recorded)
    - [x] +IER model (`ier_fold4/metrics.json` recorded)
    - [x] +HIER model (`hier_fold4/metrics.json` recorded)
    - [x] Extended metrics evaluated and logged in Project Plan §6.3

- [x] **Phase 1 Acceptance and Aggregation**
    - [x] Compile 5-fold cross-validation averages and standard deviations for all 4 models
    - [x] Confirm HIER-MIL outperforms baseline on primary classification metrics or calibration
    - [x] Update final benchmark summary tables in the Project Plan

## [/] Phase 2: Core Ablation Studies (🟢 UNLOCKED)
- [ ] Run ablation on linear vs parabola entropy routing functions
- [ ] Run ablation on warmup epochs (0 vs 5 epochs)
- [ ] Sweep auxiliary loss weights $\gamma_{patch}$ and $\gamma_{group}$

## [ ] Phase 3: Multi-class Benchmarks (🔒 Blocked)
- [ ] Run 3-class TCGA-RCC (KICH vs KIRC vs KIRP) benchmark
- [ ] Run 2-class TCGA-ESCA debug cohort benchmark
