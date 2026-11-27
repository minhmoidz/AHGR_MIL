# feasibility_report.md — CGGR (SOICT 2026)

> Stage 4 artifact. Assess compute/technical/timeline feasibility.

## Dataset availability

- **TCGA-NSCLC (LUAD vs LUSC):** YES — canonical 1043-slide split exists at
  `splits/canonical/TCGA-Lung/`; UNI2-h 1536-D features at
  `data/TCGA-Lung/all_features/`. Verified in earlier sessions.
- **TCGA-RCC:** features exist (`data/TCGA-RCC_Sample/`); splits exist
  (`splits/TCGA-RCC_Sample/fold_{0..4}.csv`).
- **CAMELYON16:** not yet present in this repo — needs acquisition/feature
  extraction OR drop it and keep RCC as the sole replication (decision point).
- ⚠ Rule: canonical Lung split only; never mix the obsolete 647-slide split.

## Baseline reproducibility

- AHGR (our baseline) on canonical Lung: previously run (results exist in
  `results/canonical/TCGA-Lung/hier_seed42_fold{0..4}/`). Will re-run or reuse
  to establish the exact baseline AUROC for this paper's protocol.
- LOO-margin primitive already implemented and validated:
  `loo_margin_true()` in `diagnostics/scripts/run_routing_audit_v2.py:116`
  (used by the routing-audit v3 that produced the ρ ≈ −0.255 finding).
  → Reuse, don't rewrite.

## Compute

- **GPU:** single RTX 4090 (24GB), confirmed available.
- **Budget estimate (from idea card):** ~4–6 GPU-day total for the full
  campaign (3 datasets × 5 folds base + LOO labels + φ training + router
  retraining + controls). Fit: YES for primary TCGA-NSCLC (~3-4 GPU-day);
  replication datasets add ~2 GPU-day.
- **Control arms** reuse the same base model (labels differ), so marginal
  compute is low.

## Implementation complexity

- New code: ~600–900 LOC (LOO label generator, z_g feature extractor, φ MLP,
  router hook into `run_ours.py`/`core_ours.py`, control-arm runner).
- Risk: integrating the hard top-k selection into the existing training loop
  (IMM/CSS pipeline) without disturbing deterministic grouping.
- Mitigation: smoke test on 1 fold before full runs (Stage 11.5 proxy).

## Timeline vs deadline (2026-09-15)

| Window | Work |
|---|---|
| 08-30 → 09-01 | Stage 1.5 dialectical validation; Stage 5-6 literature/prior-art; Stage 8-9 contracts |
| 09-01 → 09-04 | Implement LOO label gen + z_g + φ; smoke on fold 0 |
| 09-05 → 09-07 | Router integration + re-calibration; TCGA-NSCLC 5-fold main |
| 09-08 → 09-11 | Control arms + replication (RCC) |
| 09-12 → 09-14 | Analyze + write 4-6 pp draft |
| 09-14 → 09-15 | Buffer + submit |

Feasible, but tight — no room for major rework. Hardest dependency: every
stage before confirmatory experiments must complete by 09-05.

## Go/No-Go

**GO** (contingent on: re-establishing the AHGR baseline on the canonical
split; CAMELYON16 either obtained or dropped in favor of RCC-only
replication).
