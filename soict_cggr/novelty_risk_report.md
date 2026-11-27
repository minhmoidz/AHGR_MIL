# novelty_risk_report.md — CGGR (SOICT 2026)

> Stage 6 artifact. Overall threat assessment + differentiation strategy.

## Overall threat: MEDIUM (acceptable with documented differentiation)

## Primary threats (from prior_art_competition_table.md)

1. **Boundary-Aligned Contribution Routing (2026, object detection)** — HIGH.
   Learned contribution router + Spearman-alignment validation already exist in
   the literature for optical–SAR detection.
2. **MoEMambaMIL (2026, Mamba MIL)** — MEDIUM. Learned routing in the exact
   backbone family; but utilization-balancing (not contribution) target.
3. **AEM (MICCAI 2025)** — MEDIUM. Entropy-based selection; the assumption
   CGGR falsifies with measured evidence.
4. **ADMIL / Learnable Token Sparsification (2025-26)** — MEDIUM. Learned
   selectors with fidelity gaps vs oracle.

## Differentiation strategy (required for threat ≤ Medium)

CGGR's novelty is a conjunction, not a single move:

1. **WSI-MIL setting + hierarchical Mamba backbone + coordinate-KMeans
   groups**: none of the threat papers operate at the group level in Mamba
   WSI-MIL with LOO bag-logit marginals.
2. **Causal-separation constraint**: router input z_g = mean/max/std of
   FROZEN instance embeddings, explicitly EXCLUDING all within-model
   uncertainty statistics (entropy/gating/attention). This is the
   mechanism-level claim that makes the anti-alignment fix structural, and it
   is tested by the entropy-input control arm. Boundary-Aligned does not have
   this constraint; ADMIL's PriorNet still predicts attention (an
   uncertainty-side quantity).
3. **LOO marginal contribution as a supervised routing label at the bag
   level** (not modality-level, not attention-distillation): the oracle is the
   bag decision itself, so φ is trained on the exact quantity that defines
   group importance causally.
4. **Empirical foundation**: the anti-alignment (ρ=−0.255, 69.6% negative,
   AHGR-top-k < random-k) is measured on the user's own audit v3 — a novel
   diagnosis no prior MIL paper reports at the group level.
5. **Four control arms through full re-calibration** (label-permutation,
   entropy-input, oracle, random-k) attribute any AUROC gain to contribution
   grounding — stronger attribution than most selector papers.

## What must NOT be claimed before Stage 16

- "We improve SOTA" — baselines on canonical split not yet run
  (`TODO_RESULT_NEEDED`).
- "First to use LOO margins in MIL" — verify via Stage 5 lit + collision
  (Boundary-Aligned is closest; a thorough search is needed before any "first").
- Alignment claim is diagnostic (ρ≥0 by construction for any trained φ) —
  the falsification signal is AUROC under controls.

## Residual risk

- A 2025-26 WSI-MIL paper using LOO-marginal-supervised group selection may
  exist outside the 24-month retrieval window. Mitigation: run the collision
  alias channel (48-month) explicitly against
  "leave-one-out feature attribution" / "instance contribution MIL" before
  submitting (`TODO_NOVELTY_CHECK_NEEDED`).
