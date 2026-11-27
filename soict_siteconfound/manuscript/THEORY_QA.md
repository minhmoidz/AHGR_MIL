# Theory QA — Sharpness Corollary

## Scope

This audit covers only the corollary inserted immediately after Theorem 1
(label: thm:pairwise) and its proof. Theorem 1, its proof, experimental
results, tables, and numerical claims were not changed.

## Proof audit

- **Common completion:** The hypothesis requires one common completion
  \(K\in\mathcal C\) to realize each entire missing-cell contrast vector.
  It does not complete the two predictors independently.
- **Joint attainability:** The assumption quantifies over every vector in
  \([-1,1]^{|\mathcal T\setminus\mathcal O|}\). Coordinatewise
  attainability alone would not suffice.
- **Nonnegative weights:** The proof explicitly uses \(Q(c)\geq0\), in
  agreement with the manuscript's definition of the target distribution.
- **Missing target mass:** The proof uses the existing definition
  \[
  \omega=\sum_{c\notin\mathcal O}Q(c).
  \]
- **Full interval attainability:** Joint product-set attainability gives
  \[
  \sum_{c\notin\mathcal O}Q(c)[-1,1]=[-\omega,\omega].
  \]
  Hence every missing contribution in the interval is attainable, not only
  the endpoints. Translation by \(\Delta_{\mathcal O}\) gives the exact
  identified set.
- **Qualification:** The sentence following the proof states that the
  assumption is deliberately strong and that predictor structure or
  cross-cell constraints can yield a strictly smaller identified set.

## Novelty and scope check

The corollary is framed as a completeness property of the existing CABV
envelope. It does not claim new partial-identification theory, a novel
sharpness theorem, or a first sharp bound.

## Verdict

**PASS.** The proof is valid under the stated joint-attainability assumption
and is consistent with the notation and scope of Theorem 1.
