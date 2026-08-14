# Candidate A Rebuild Target Result Contract

**Status:** EXPLORATORY / NO PAPER CLAIM AUTHORIZED
**Date:** 2026-07-29

## Scope of Contract
This contract defines the target expectations for the R3a legacy replay and the R3b/R4 fresh rebuild.

## 1. Legacy Replay Coherence (R3a)
- The vendored historical source must successfully load the legacy `fold_0` checkpoint.
- Predictions on the validation set must align exactly or within acceptable precision limits with the legacy `predictions.csv`.
- This is NOT paper evidence; it only proves historical source correctness.

## 2. Rebuild Smoke Test (R3b)
- Forward and backward passes must execute without NaN/Inf.
- Model must generate strict validation metrics deterministically.
- All selection outputs and schema validations must succeed without touching test paths.

## 3. Fresh Rebuild Performance (R4)
- (Deferred until explicitly authorized)
- Target: Validate strong discrimination and calibration on `TCGA-ESCA` vs baselines. 
- Warning: Fresh rebuild must NOT target historical scores; any discrepancy must be documented as natural variance in the new isolated environment.
