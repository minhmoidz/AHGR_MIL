# research_direction.md — CGGR → Diagnosis-paper (SOICT 2026)

> Stage 13 artifact. Updated 2026-09-01 (v2.0 — pivoted).

## Direction (v2.0)

We investigated whether a contribution-grounded group router (CGGR: MLP phi(z_g)
predicting leave-one-out bag-logit marginal contributions delta_g) could replace
the anti-aligned entropy router (AHGR) in GMMamba WSI-MIL and recover the oracle
headroom. Findings:

1. CONFIRMED (novel): AHGR's entropy-based group reweighting is anti-aligned
   with true group importance (pooled Spearman rho = -0.257, reproduced on the
   canonical fold-0 checkpoint; 69.6% of slides negative).
2. CONFIRMED: oracle leave-one-out-marginal selection recovers headroom
   (top-3 slide AUROC 0.9432 vs full 0.9183, +0.025).
3. CONFIRMED: AHGR entropy-based top-k is worse than random-k
   (0.8629 vs 0.9266 at k=3).
4. PARTIAL: a learned surrogate (phi_topk on content features) beats entropy
   selection but does NOT beat random-k at default k=3 (0.9248 vs 0.9266);
   router-integrated re-training (fold 0) did not improve over the AHGR baseline
   (val_best 0.871 vs 0.917).

CONCLUSION / PIVOT: the method-superiority claim is not supported. The
contribution is re-framed as a DIAGNOSIS paper: entropy-guided group
reweighting is anti-aligned with group importance, contribution-grounded
selection recovers headroom, and a learned surrogate approaches (but does not
exceed) random selection at the default budget. The primary novelty is the
measured group-level anti-alignment + oracle-headroom analysis.

## Expected outcome

A 4-6 page SOICT paper presenting the mechanism analysis with existing evidence
(no new GPU training required):
- Diagnosis of entropy anti-alignment in Mamba group-MIL (novel measurement).
- Oracle headroom of contribution-grounded selection.
- Surrogate result as an honest open problem / limitation.
