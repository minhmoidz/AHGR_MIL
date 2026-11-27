# Theory audit

## Proposition 1: single-model outer bound

**Statement audited:** for bounded additive utility \(u_f\in[0,1]\),

\[
\theta_Q(f;K)\in[L_f,L_f+\omega],\qquad
\omega=\sum_{c\notin\mathcal O}Q(c).
\]

The observed contribution is fixed by a valid completion on \(\mathcal O\).
Every missing-cell mean lies in \([0,1]\); nonnegative weights therefore put
the missing contribution in \([0,\omega]\). The manuscript correctly limits
sharpness to completion classes permitting the endpoint utilities in one valid
completion. **VALID.**

## Theorem 1: pairwise outer envelope

The source defines fixed predictors on the same units and uses one common
completion \(K\):

\[
\Delta_Q=\Delta_{\mathcal O}
+\sum_{c\notin\mathcal O}Q(c)d_c(K),
\quad d_c(K)\in[-1,1].
\]

Because \(Q(c)\ge0\) and the missing weights sum to \(\omega\), the missing
contribution is in \([-\omega,\omega]\). The endpoint statements correctly
require all positive-weight missing cells to attain the corresponding endpoint
under the same valid common completion. **VALID.**

## Corollary 2: sharpness under product attainability

The corollary requires that every vector in
\([-1,1]^{|\mathcal T\setminus\mathcal O|}\) be jointly realized by a common
\(K\in\mathcal C\). Under this deliberately strong condition,

\[
\sum_{c\notin\mathcal O}Q(c)[-1,1]=[-\omega,\omega],
\]

so every interior value as well as both endpoints is attainable. The following
sentence explicitly warns that predictor and cross-cell constraints can shrink
the identified set. **VALID.**

## Proposition 2: cell-wise constrained envelope

The premise applies \(\ell_c\le d_c(K)\le u_c\) to every valid common
completion and every unsupported cell, with
\(-1\le\ell_c\le u_c\le1\). Multiplication by nonnegative \(Q(c)\), summation,
and addition of \(\Delta_{\mathcal O}\) gives exactly

\[
\left[
\Delta_{\mathcal O}+\sum_{c\notin\mathcal O}Q(c)\ell_c,
\Delta_{\mathcal O}+\sum_{c\notin\mathcal O}Q(c)u_c
\right].
\]

Setting \(\ell_c=-1,u_c=1\) recovers Theorem 1 exactly. The text states that
these restrictions must be externally justified and cannot be inferred from
observed-support reweighting. **VALID.**

## Certification slack

The manuscript defines
\(\gamma=|\widehat\Delta_{\mathcal O}|-\omega-\delta\). It interprets
\(\gamma>0\) as clearing the support-certification margin and \(-\gamma\) for
\(\gamma\le0\) as vertical boundary distance. It expressly says that this is
not an acquisition budget because revealed outcomes can move the center. It
does not call \(\gamma\) confidence, probability, sample size, or calibrated
uncertainty. **VALID.**

## Proposition 3: finite-reference acquisition

For one declared cell per slide, equal reveal cost, and a fixed finite
reference, the manuscript defines

\[
w_j=\frac{Q(c_j)}{N_{c_j}},\qquad
W_b=\sum_cQ(c)\left(1-\frac{m_c(b)}{N_c}\right)
=\sum_{j\ \mathrm{unrevealed}}w_j.
\]

Revealing slide \(j\) reduces width by the fixed amount \(w_j\). If a selected
slide has lower weight than an unselected slide, exchanging them cannot
increase remaining width. Descending \(w_j\) therefore minimizes every
\(W_b\), and consequently any nonnegative weighted sum including area under a
fixed-horizon width-budget curve. The mandatory limitation is present:
width-optimality need not produce earliest certification because revealed
outcomes also move the envelope center. **VALID UNDER THE STATED ASSUMPTIONS.**

## Scope and notation checks

- Common completion is used consistently in pairwise results: **YES**.
- Joint attainability is required before calling the entire interval the
  identified set: **YES**.
- All uses of \(Q\) require nonnegative weights summing to one: **YES**.
- Additive bounded utility scope is explicit; AUROC is excluded: **YES**.
- Plug-in envelopes are distinguished from population confidence intervals:
  **YES**.
- No new partial-identification-theory claim is made: **YES**.

**Theory verdict: PASS.**
