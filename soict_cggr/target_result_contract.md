# target_result_contract.md — CGGR (SOICT 2026)

> Stage 9 artifact. **LOCKED 2026-08-30, BEFORE any confirmatory experiment.**
> This contract cannot be lowered after results are seen.

## Minimum acceptable result (pass/fail conditions)

**PASS (paper submittable to SOICT as an empirical mechanism paper) requires:**

1. **Primary (TCGA-NSCLC, 5-fold, canonical split):** mean slide AUROC of the
   φ(z_g) router > entropy-AHGR baseline by **≥ +0.5 pp**, AND
2. **Negative control:** label-permuted φ returns slide AUROC to **at or below
   the AHGR baseline** (within noise, i.e. gain attributable to labels, not to
   the MLP architecture), AND
3. **Alignment diagnostic:** ρ(s_g, δ_g) > 0 on held-out groups (vs AHGR's
   −0.255), reported as diagnostic.
4. **Mechanism control:** entropy-input φ does NOT beat baseline (isolates
   causal separation) — *soft*: if it does beat baseline, the causal-separation
   claim (C5) is downgraded to a contribution-grounding claim only.

**FAIL (fallback to mechanism-analysis paper / lower-tier / arXiv):**
- AUROC gain < +0.5pp, OR
- Permutation control retains the gain (gain from architecture not labels), OR
- φ-top-k < random-k with ρ ≤ 0 (LOO labels unpredictable from frozen content
  features — mechanism inoperative).

## Required baselines (locked)

- AHGR (entropy router) — our baseline, canonical split, re-run to confirm.
- Random-k floor; oracle-support top-3 ceiling (positive control).
- External baselines (GMMamba, MambaMIL, TransMIL, ACMIL, DSMIL, IBMIL) —
  NOT required for submission if the mechanism/control story is clean; they
  strengthen the paper if time allows (`TODO_RESULT_NEEDED`).

## Required datasets

- Primary: TCGA-NSCLC (canonical 1043-slide split), 5-fold patient-stratified.
- Replication (if time): TCGA-RCC (5-fold) — CAMELYON16 only if obtainable
  (else RCC-only replication).

## Required ablations / controls

- (a) label-permutation negative control
- (b) entropy-input φ control
- (c) oracle δ_g positive control
- (d) random-k floor
- k-sweep (1..m)
- All arms through the full single-round re-calibration pipeline.

## Claims allowed on PASS / forbidden on FAIL

- PASS: C2–C7 claims in contribution_contract.md, framed as
  "contribution-grounded selection improves over entropy selection".
- FAIL: No performance claim; pivot to mechanism-analysis framing or
  `/pivot-decision`.

## Fallback plan

1. Mechanism-analysis framing: "Entropy routing is anti-aligned; a
   contribution-grounded router recovers oracle headroom" — submittable even
   without beating AHGR if alignment + controls are clean.
2. If control arms inconsistent → diagnose (Stage 12 loop), do not paper.
