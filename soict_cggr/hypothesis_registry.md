# hypothesis_registry.md — CGGR (SOICT 2026)

> Stage 2 artifact. Format per `22_HYPOTHESIS_REGISTRY.md`.

## HYP-CGGR-001 (primary, active)

- **Statement:** If group selection uses a learned predictor φ(z_g) of the
  leave-one-out marginal contribution δ_g (computed from uncertainty-free
  content features) instead of the within-model entropy statistic, then on
  TCGA-NSCLC 5-fold patient-stratified CV the router alignment
  ρ(s_g, δ_g) flips from ≈ −0.255 (AHGR) to positive AND mean slide AUROC
  improves over the entropy-AHGR baseline, approaching the oracle top-k
  ceiling, while a label-permuted φ returns AUROC to baseline.
- **Research question:** Does contribution-grounded (LOO-marginal) group
  selection with causally-separated input improve slide AUROC over
  entropy-based group reweighting in GMMamba WSI-MIL, on TCGA-NSCLC?
- **H0 (null):** φ-router AUROC ≤ entropy-AHGR AUROC (no improvement), or
  alignment not positive.
- **H1 (alt):** φ-router AUROC > entropy-AHGR AUROC by the minimum meaningful
  delta (≥ +0.5 pp), with positive alignment.
- **Minimum meaningful delta:** ≥ +0.5 pp mean slide AUROC (5-fold).
- **Falsification prediction (from idea card):** 5-fold GMMamba on TCGA-NSCLC
  (+RCC, CAMELYON16 replication); metric = slide AUROC. Load-bearing variable:
  s_g = φ(z_g). Negative control: label-permuted δ_g → AUROC returns to
  baseline AHGR. Positive control: oracle δ_g → ≈ +0.02 AUROC. Entropy-input
  control (same architecture, input=entropy) must NOT beat baseline → isolates
  causal separation.
- **Failure modes acknowledged:**
  1. δ_g labels are non-stationary (head re-training changes the oracle) — mitigated by single re-calibration round.
  2. Content features z_g may carry insufficient signal to predict δ_g.
  3. Trained-φ alignment is non-negative by construction (ρ ≥ 0) — alignment is diagnostic only; AUROC under controls is the decisive signal.
- **Dialectical validation (Stage 1.5):** PENDING — must run constructive +
  adversarial before any experiment.
- **Status:** active (not yet dialectically validated).

## HYP-CGGR-002 (secondary, active)

- **Statement:** The causal-separation constraint (input features exclude all
  uncertainty statistics) is the operative mechanism, not the LOO labels per se.
- **Test:** entropy-input control arm (identical φ architecture + LOO labels,
  input = per-group attention entropy) must fail to beat baseline.
- **Status:** active (tested by control arm b).

## HYP-CGGR-001 update (Stage 13, 2026-08-30)
- Status: PARTIALLY SUPPORTED / NARROWED.
  CONFIRMED: (a) AHGR entropy anti-aligned (pooled rho=-0.257, reproduced);
  (b) oracle δ_g selection recovers headroom (k=3: 0.9432 vs full 0.9183, +0.025);
  (c) entropy top-k worse than random (0.8629 vs 0.9266 at k=3).
  NOT YET CONFIRMED: learned φ surrogate ≥ random at default k=3 (0.9248 vs 0.9266).
  φ_topk beats entropy robustly and beats random at k=1,2,7.
- Dialectical/validation update: hypothesis narrowed to "contribution-grounded
  selection improves over entropy selection; the learned surrogate approaches
  (not yet exceeds) random at default k — mechanism diagnosis is the primary
  contribution, surrogate quality is the open engineering target."
