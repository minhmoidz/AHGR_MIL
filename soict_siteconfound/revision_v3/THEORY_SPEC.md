# THEORY_SPEC (v2, post-review) — corrected estimand, positivity and predictor-aware bounds

The normative text is `soict_siteconfound/theory.md` (v4 as of this pass) and
`soict_siteconfound/manuscript/paper.tex` Sect. 3. The executable implementation is
`soict_siteconfound/bounds_engine.py`, tested in `soict_siteconfound/test_bounds_engine.py`.

## Why this document has a "v2": what a reviewer found wrong in the first pass

A reviewer checked the first W2 pass (theory.md v3) against the actual proof text, not just the
headline claims, and found two residual defects that this pass fixes:

1. **Population/plug-in conflation (R01/R03 residual).** v3's Proposition 1 proof literally wrote
   \(R_Q(f)=\sum_{(s,y)\in\mathcal O_n}Q(s,y)\,\hat r_f(s,y)\) — an "=" between the population
   estimand and a finite-sample empirical average. Fixed in theory.md v4: Proposition 1 is stated
   and proved entirely in terms of the population law \(P\) and population conditional expectations
   \(r_f\); the empirical/plug-in estimator \(\hat r_f\) is introduced only in a separate,
   explicitly-labeled remark under Corollary 3, never inside an identification proof.
2. **Necessity condition too strong (residual R01).** v3 required the missing cell's loss to reach
   *exactly* 0 and 1 ("cell-separating"). That is sufficient but not necessary for non-
   identification, and conflates "identification fails" with "the sharp bound is the full [0,1]
   envelope". Fixed in theory.md v4 via the **achievable range** \(A_{f,\ell}(s,y)\subseteq[0,1]\):
   non-identification requires only that this set have more than one point (e.g. a bounded loss
   that can vary between 0.2 and 0.8 at a missing cell is enough); the *width* of the resulting
   sharp interval is set by the actual achievable range \([a_c,b_c]\), which equals \([0,1]\) only
   under the common special case of 0–1 loss with an \(X\)-responsive predictor.

Proposition 2 (exact value for a site-only/constant predictor) is unaffected by either fix, and is
in fact **generalized**: the driving property is "loss is \(X\)-invariant at the cell", which is a
property of the predictor, not specifically of 0–1 loss — so in principle it also covers a
site-only *probabilistic* predictor under Brier/NLL, though `bounds_engine.py` does not implement
that generalization yet (documented gap, not a theory gap).

## What changed in the engine this pass

- `bounds_engine.pushforward_target` / `unsupported_mass` (new): correct, full-target-grid
  domain-coarsening pushforward, replacing a bug in `w1_domain_resolution_audit.py` that only
  pushed forward *observed* D0 cells and therefore always returned omega=0 regardless of the actual
  mapping (R04 residual). Two counterexamples in `test_bounds_engine.py` show coarsening does not
  always resolve missing cells (two label-0-only domains merged stay label-1-empty) and sometimes
  does (label-complementary domains merged become fully observed). Corrected pushforward omega,
  verified against an independently-computed reviewer reference: **lung 0.10294117647058824,
  kidney 0.37575757575757557**.
- `bounds_engine.fixed_collection_accuracy_bounds` (new): implements the plan's Section 6.3
  *preferred* OOF option (fixed collection \(\{f_k\}\), published fold weights, per-fold-own-test
  support), resolving R05 by actually computing it rather than only labeling the pooled fallback.
  On the real HIER/IER predictions this gives materially wider bounds than the pooled computation
  (e.g. HIER: pooled `[0.464,0.964]` vs. fixed-collection `[0.338,0.965]`), and both still contain
  the exact site-only value 0.5 — so the paper's "contains the site-only benchmark" claim now rests
  on the more defensible construction, not the under-stated pooled one.
- Input validation (`validate_target`, `validate_cell_accuracy`, consistency checks inside
  `predictor_aware_accuracy_bounds`): rejects negative/NaN target weights, weights not summing to 1
  within tolerance, cell accuracies outside \([0,1]\), reversed intervals, and a declared CONSTANT/
  SITE_ONLY predictor whose supplied observed accuracies are inconsistent with that declaration.
  See `test_bounds_engine.py`'s validation tests.

## Verification

```
python3 -m pytest soict_siteconfound/test_bounds_engine.py soict_siteconfound/test_siteconfound.py -q
```

Recomputation scripts (deterministic, re-run any time against the frozen canonical splits and
existing OOF predictions):

```
python3 soict_siteconfound/revision_v3/w1_domain_resolution_audit.py
python3 soict_siteconfound/revision_v3/w2_predictor_bounds_recompute.py
python3 soict_siteconfound/revision_v3/w2_target_sensitivity_recompute.py
```

## Still not done (unchanged from the first pass, listed for honesty)

- R06/R07 (inference-side estimand/clustering unification) — see `revision_v3/INFERENCE_SPEC.md`.
- Probabilistic-loss generalization of Proposition 2 is stated in theory but not implemented.
- No confidence-set construction for the identified region exists in this project (R15's
  remaining gap, stated as such in theory.md rather than implied to exist).
