# experiment_matrix.md — CGGR (SOICT 2026)

> Stage 10 artifact. Budget defined BEFORE experiments. Rows distinguish
> exploratory (diagnostic, no claims) vs confirmatory (paper claims).

## Budget
- GPU: 1× RTX 4090 (24GB). max_runs budget ≈ 6 GPU-day. crash_threshold: 2 crashes → stop & diagnose.

## Protected files (evaluation harness — NEVER modify)
- `common_evaluator.py` (root) — THE evaluator.
- `splits/canonical/TCGA-Lung/*` — frozen split.
- Canonical grouping (G=10, seed=0) in `Meta_Ours/utils/canonical_grouping.py`.

## Exploratory experiments (discover, no claims)

| ID | Purpose | Method/Config | Dataset | Metric | Budget |
|----|---------|---------------|---------|--------|--------|
| EXP-CGGR-SMOKE | Confirm LOO primitive reproduces audit v3 ρ≈−0.255 + φ can predict δ_g | reuse `loo_margin_true` on fold0; train φ; measure ρ(φ(z),δ) | TCGA-NSCLC fold0 | ρ | 0.25 GPU-day |
| EXP-CGGR-FEAT | Which z_g (mean/max/std) best predicts δ_g? feature ablations | φ with each stat subset | fold0 | ρ, MSE | 0.25 GPU-day |

## Confirmatory experiments (paper claims, must meet TRC)

| ID | Arm | Method | Dataset | Metric | Budget |
|----|-----|--------|---------|--------|--------|
| EXP-CGGR-MAIN | φ-router (LOO-marginal, causal-separated) 5-fold | train base AHGR → LOO labels → φ → top-k router → retrain head → re-calibrate φ | TCGA-NSCLC | slide AUROC, ρ, k-sweep | 3-4 GPU-day |
| EXP-CGGR-CTRL-a | label-permutation negative control | same pipeline, shuffled δ_g labels | TCGA-NSCLC | slide AUROC | 0.5 GPU-day |
| EXP-CGGR-CTRL-b | entropy-input φ control | same φ arch, input = per-group entropy | TCGA-NSCLC | slide AUROC | 0.5 GPU-day |
| EXP-CGGR-CTRL-c | oracle positive control | select by true δ_g at inference | TCGA-NSCLC | slide AUROC (≈+0.02) | 0.25 GPU-day |
| EXP-CGGR-CTRL-d | random-k floor | uniform random k groups | TCGA-NSCLC | slide AUROC | 0.25 GPU-day |
| EXP-CGGR-RCC | main + controls replication | same as above | TCGA-RCC | slide AUROC | 1-2 GPU-day |

## Exploratory vs confirmatory rule
- No confirmatory run until EXP-CGGR-SMOKE passes (LOO ρ reproducible + φ has signal).
- No full 5-fold until fold0 smoke on the full pipeline passes (Stage 11.5 proxy).

## Seed / std policy
- Seed 42 everywhere (canonical). Population std (÷N=5) for all tables — per project convention.
