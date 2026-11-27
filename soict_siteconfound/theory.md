# CABV 2.0: estimands and empirical support

Revision v4 (2026-09-05, second pass after reviewer feedback). Revision v3 fixed the R01
iff-overclaim by splitting Proposition 1 into sufficiency/necessity, but a reviewer who checked the
proof text directly found two further defects that v3 still had:

1. The sufficiency proof wrote \(R_Q(f)=\sum_{(s,y)\in\mathcal O_n} Q(s,y)\,\hat r_f(s,y)\) —
   equating the **population estimand** \(R_Q(f)\) with a **finite-sample plug-in estimator**
   \(\hat r_f\). These are different objects (R01/R03 residual): identification is a property of the
   population law \(P\), not of any particular sample statistic computed from \(n\) observations.
   Fixed below by stating Proposition 1 entirely in terms of \(P\) and \(r_f\) (population
   conditional expectations), and introducing \(\hat r_f\) only in a clearly separate remark about
   estimation, never inside an identification proof.
2. The necessity argument required the missing cell's loss to be drivable to *exactly* 0 and
   exactly 1. That is sufficient for non-identification but not necessary: a bounded loss that can
   only be made to vary between, say, 0.2 and 0.8 at the missing cell (because \(f\)'s reachable
   outputs there don't span the full loss range) still makes \(R_Q(f)\) non-identified, but the
   *sharp* interval contribution from that cell is \([0.2,0.8]\)-scaled, not \([0,1]\)-scaled.
   Conflating "identification fails" with "the sharp bound is the full \([0,1]\) worst case" is a
   distinct error from R01's original iff-overclaim, and is fixed below by introducing the
   **achievable range** of a cell explicitly.

Nothing below claims a stronger result than v3; the corrections are entirely in the direction of
precision, and the site-only/constant exact-value result (Proposition 2) is unaffected and, if
anything, generalizes further (see the note at the end of Proposition 2).

## Setting

Let \(P\) denote the (unknown) **population** data-generating law of \((S,X,Y)\): \(S\in\mathcal S\)
a source domain (TCGA TSS code, or a coarser source-name domain — see
`revision_v3/source_mapping_review.md` for why these are not the same thing), \(Y\in\mathcal Y\) the
prediction target, \(X\) the observed image or representation. Let \(f\) be a **fixed** predictor
(already trained; not re-estimated as data changes) and \(\ell(f(X),Y)\in[0,1]\) a bounded loss.
Define the **population cell risk**

\[
r_f(s,y)=\mathbb E_P[\ell(f(X),Y)\mid S=s,Y=y],
\]

a functional of \(P\), defined whenever \(P(s,y)>0\) (otherwise the conditioning event has zero
probability and the conditional expectation is not pinned down by \(P\) — see Proposition 1'
below). The target distribution \(Q\) states which site-label cells the evaluation is intended to
represent. The **estimand** is the target-standardized model risk

\[
R_Q(f)=\sum_{s\in\mathcal S}\sum_{y\in\mathcal Y} Q(s,y)\,r_f(s,y),
\]

a property of \(P\), \(f\), \(\ell\) and \(Q\) alone — **not** of any particular finite sample. This
is a model-evaluation estimand, not automatically a causal effect of site; CABV does not assess
exchangeability, consistency, interference or transportability.

**Identification vs. estimation, kept separate throughout this file:** "\(R_Q(f)\) is identified
from \(P\)" means \(R_Q(f)\) is a well-defined, single-valued function of \(P\) alone — knowing \(P\)
exactly (as a mathematical object) pins down \(R_Q(f)\) with no further unverifiable assumption.
This is a statement about the map \(P\mapsto R_Q(f)\), and it makes no reference to any finite
sample size. A separate, later question (Corollary 3's plug-in remark) is how to *estimate*
\(R_Q(f)\) or its identified region from \(n\) observations; the two questions have different
proofs and different error sources (identification failure vs. sampling error) and must not share
one formula.

## Sample support vs. population support (R03)

Two different objects are both called "support" informally and must be kept separate:

- **Population support** \(\mathcal O_P=\{(s,y):P(s,y)>0\}\): a property of the (unknown) full-data
  law. A cell outside \(\mathcal O_P\) is a **structural zero** — impossible under the population,
  and no amount of additional sampling will ever populate it.
- **Sample (registry) support** \(\mathcal O_n=\{(s,y): n_{sy}>0\}\) for a finite registry of size
  \(n\): a property of the data actually collected. A cell outside \(\mathcal O_n\) is only known to
  be **empirically unobserved** — it could be a structural zero, or simply not yet sampled (small
  \(n\), rare cell, or a collection process that has not reached that site).

CABV audits \(\mathcal O_n\), not \(\mathcal O_P\), because \(\mathcal O_P\) is never directly
observable from a finite registry. We define \(\omega_n=\sum_{(s,y)\notin\mathcal O_n}Q(s,y)\), the
**empirically unobserved target mass**, purely as a property of the registry and the declared
target — no assumption about the population is needed to compute it. Reading \(\omega_n>0\) as
evidence of a *population* non-identification width (i.e., treating \(\mathcal O_n\) as if it were
\(\mathcal O_P\)) is an additional inferential step that must be stated explicitly wherever it is
invoked. A single patient occupying a cell moves it from "empirically unobserved" to "empirically
observed" without saying anything about precision, variance, or transportability of an estimate
computed from it.

## Three different quantities

1. **Observed pooled risk** uses \(Q=P(S,Y)\): estimable from held-out observations, but it inherits
   their site-label composition (it answers "how well does \(f\) do on data shaped like this
   registry", not "how well does \(f\) do under some other target").
2. **Local within-site contrast** at site \(s\), for labels \(a,b\), is \(r_f(s,a)-r_f(s,b)\).
   Empirical support requires **both** \((s,a)\) and \((s,b)\) in \(\mathcal O_n\) — distinct from
   *any-pair* support (some pair jointly observed at \(s\)) and *all-label* support (every label
   observed at \(s\)); collapsing these three was the R09 defect for the 3-class kidney task.
3. **Target-standardized risk** uses a declared \(Q\); it requires \(\mathcal O_n\)-support for
   every cell receiving positive target mass.

Patient-disjointness concerns dependence and leakage. It does not create a missing site-label cell
and therefore cannot repair a positivity failure (Corollary 2).

## Proposition 1 — sufficiency of positivity (population-level, unconditional)

For a fixed predictor \(f\) and loss \(\ell\in[0,1]\): if \(Q(s,y)>0 \Rightarrow P(s,y) > 0\) for
every \((s,y)\) (i.e. \(Q\)'s support \(\subseteq\mathcal O_P\)), then \(R_Q(f)=\sum_{(s,y)}Q(s,y)\,
r_f(s,y)\) is a well-defined functional of \(P\) alone: every term \(r_f(s,y)\) in the sum is a
conditional expectation under \(P\) at a cell where \(P\) assigns positive probability, hence is
itself a functional of \(P\), and \(R_Q(f)\) is a finite weighted sum of such functionals. This
holds for **every** fixed \(f\) and every loss bounded in \([0,1]\), with no assumption on \(f\)'s
structure. (This is purely a statement about \(P\); it says nothing yet about estimating \(R_Q(f)\)
from a finite sample — see the plug-in remark after Corollary 3.)

## The achievable range of a missing cell

Fix a cell \((s^*,y^*)\) with \(P(s^*,y^*)=0\) and \(Q(s^*,y^*)>0\). Because \(P\) assigns this
event zero probability, \(P\) says nothing about the conditional law of \(X\) there: any full-data
law \(\tilde P\) that agrees with \(P\) wherever \(P\) has positive probability, and is otherwise
unconstrained at \((s^*,y^*)\), is compatible with the same observed \(P\). Define the
**achievable range**

\[
A_{f,\ell}(s^*,y^*)=\Big\{\,\mathbb E_{K}[\ell(f(X),y^*)] \;:\; K \text{ a conditional law of } X
\text{ compatible with } (S,Y)=(s^*,y^*)\Big\}\subseteq[0,1].
\]

Two facts about \(A_{f,\ell}(s^*,y^*)\) drive everything below:

- **If \(\ell(f(X),y^*)\) does not depend on \(X\) at all** (e.g. \(f\) is constant, or \(f\) is a
  function of \(S\) alone so its output at \(S=s^*\) is fixed regardless of \(X\)), then
  \(A_{f,\ell}(s^*,y^*)\) is a **single point**: every compatible \(K\) gives the same expectation,
  because the quantity being averaged does not vary. \(r_f(s^*,y^*)\) is pinned to that point
  regardless of which extension of \(P\) is chosen — Proposition 2 below.
- **Otherwise**, \(A_{f,\ell}(s^*,y^*)\) is generically an interval \([a_{c},b_{c}]\) with
  \(a_c=\operatorname*{ess\,inf}_{x}\ell(f(x),y^*)\) and \(b_c=\operatorname*{ess\,sup}_x
  \ell(f(x),y^*)\) over whatever set of \(x\) values the modeling assumptions allow to appear at
  that cell (a degenerate/near-degenerate \(K\) attains each endpoint). **Under 0–1 loss**, if some
  reachable \(x\) gives \(f(x)=y^*\) (loss 0) and some other reachable \(x\) gives \(f(x)\ne y^*\)
  (loss 1) — true for essentially any predictor that responds to \(X\) and is not restricted to a
  single output near that cell — then \(a_c=0,\ b_c=1\): the full worst-case envelope. **Under a
  general bounded loss** (e.g. a soft/probabilistic loss whose achievable values are structurally
  narrower, such as a predictor whose outputs at that cell are confined to \([0.2,0.8]\)), the
  achievable range can be a strict subinterval of \([0,1]\), e.g. \([a_c,b_c]=[0.2,0.8]\): the loss
  can *vary* (so \(R_Q(f)\) is still not identified) without being able to *reach* 0 or 1.

## Proposition 1' — necessity requires the achievable range to be non-degenerate (corrects R01, and corrects a residual conflation in the v3 draft of this file)

If \(A_{f,\ell}(s^*,y^*)\) contains at least two distinct values while \(Q(s^*,y^*)>0\) and
\((s^*,y^*)\notin\mathcal O_P\) (population support failure / unobserved under \(P\); audited empirically
via \((s^*,y^*)\notin\mathcal O_n\)), then \(R_Q(f)\) is **not identified**:
picking two full-data laws that realize two different values \(v_1\ne v_2\in A_{f,\ell}(s^*,y^*)\)
at that cell (and agree with \(P\) everywhere else) gives the same observed \(P\) but
\(R_Q(f)\) values differing by \(Q(s^*,y^*)\,|v_1-v_2|\ne0\). **This is the correct, general
non-identification condition** — it requires only that the loss can be made to vary at the missing
cell, *not* that it can be driven all the way to 0 and 1. The v3 draft of this file stated the
condition as "\(f\) can incur both loss 0 and loss 1" (a "cell-separating" predictor); that is
sufficient for non-identification but conflates it with the separate, stronger question of *how
wide* the resulting sharp interval is (answered by \(a_c,b_c\) above, not always \(0,1\)).

**Corrected statement:** \(R_Q(f)\) is not identified at a missing cell with positive target mass
whenever \(A_{f,\ell}(s^*,y^*)\) is non-degenerate (more than one point) — regardless of whether its
endpoints are \(0,1\) or some narrower \([a_c,b_c]\subset[0,1]\). If \(A_{f,\ell}(s^*,y^*)\) is
degenerate (a single point — Proposition 2's case), no such pair of laws exists and \(R_Q(f)\) may
remain identified without positivity. A constant predictor is the example used in v3 for
non-degeneracy failing; it remains a valid example of the degenerate case, but it is a special case
of "loss does not depend on \(X\)", not the only route to degeneracy.

*Practical reading:* the generic worst-case \([0,1]\) fill-in (Corollary 3) is the correct
per-cell range only when the achievable range is actually \([0,1]\) — the common case for 0–1 loss
with an \(X\)-responsive predictor — and it must not be applied uniformly to every predictor and
every loss compared in the same table without checking this. This is exactly the R02 defect: the
previous `partial_identification.model_bound` applied the identical \([0,1]\)-fill-in envelope to a
TSS-only lookup predictor (achievable range is a single point there — see Proposition 2) and to the
audited MIL models, producing an apples-to-oranges ">94% interval overlap" comparison.

## Proposition 2 — exact value when the loss is \(X\)-invariant at a cell (generalizes the R02 fix)

Let \(f\) be such that \(\ell(f(X),y)\) does not depend on \(X\) at cell \((s,y)\) — this holds
whenever \(f(x)=g(s)\) for some \(g:\mathcal S\to\mathcal Y\) (a **site-only** predictor, e.g. any
TSS-lookup or source-name-lookup baseline, which is defined *as* a function of the domain code
alone) or when \(f\) is a constant predictor. Then \(A_{f,\ell}(s,y)\) is a single point at *every*
cell, whether or not \((s,y)\in\mathcal O_n\), and \(r_f(s,y)\) is known **without positivity**, as
long as \(g(s)\) is known for every \(s\) with positive \(Q\)-mass (e.g. from training data at site
\(s\), or from any other observed label there, since \(g\) does not depend on \(y\)). Consequently
\(R_Q(g)=\sum_{s,y}Q(s,y)\,\ell(g(s),y)\) is **exactly computable** for any declared \(Q\), including
on target cells absent from \(\mathcal O_n\).

**Under 0–1 loss**, \(\ell(g(s),y)=\mathbb 1[g(s)\ne y]\), and if \(Q(\cdot\mid s)\) is itself
uniform over \(K=|\mathcal Y|\) labels at every site with positive mass, accuracy is exactly
\(1/K\) for *any* site marginal \(Q(s)\) and regardless of missing cells: no interval, and no
missing-cell fill-in, is needed or appropriate for this predictor class.

**Correction/generalization vs. v3:** the v3 draft of this file said this exact-value result does
*not* extend to probabilistic scoring rules (Brier, NLL). That blanket statement was too strong.
The property driving Proposition 2 is that \(\ell(f(X),y)\) is \(X\)-invariant at the cell — a
property of \(f\) (does its output depend on \(X\) at all, beyond \(S\)?), not of the specific loss
\(\ell\). If a site-only or constant predictor outputs a *probability* \(p_s\) (rather than a hard
label) that likewise depends only on \(s\), then \(\text{Brier}(p_s,y)\) and \(\text{NLL}(p_s,y)\)
are *also* \(X\)-invariant given \((s,y)\), and the same exact-computability argument applies to
them too, in principle. What does **not** generalize is the specific numeric identity "accuracy
\(=1/K\)" — that is particular to 0–1 loss under a label-uniform target. `bounds_engine.py` does
**not** currently implement the general (non-0–1-loss) case; this is a documented engineering gap
(tracked under R02/R17), not a theoretical limitation.

Do **not** apply Proposition 2 to a predictor whose output genuinely varies with \(X\) beyond what
\(S\) determines (essentially all real image/foundation-model classifiers), nor to an abstaining
predictor without a separate derivation for the abstention rule.

## Corollary 1 — local contrasts

A local contrast between labels \(a\) and \(b\) at site \(s\) has empirical support only if
\((s,a)\in\mathcal O_n\) and \((s,b)\in\mathcal O_n\). If every site contains a single label, no
within-site class contrast is empirically supported. Special case of the pair/any-pair/all-label
distinction above.

## Corollary 2 — split invariance

Any split that partitions only observed samples preserves \(\mathcal O_n\) (and, under the belief
that \(\mathcal O_n\) tracks \(\mathcal O_P\), preserves structural zeros). Patient-disjoint, random
and stratified splitting cannot make a target-standardized estimand supported when its required
cells are absent from the registry.

## Corollary 3 — identified interval, and the plug-in estimator (kept explicitly separate)

**Identified region (population-level).** Let \(\mathcal O_n\) be the registry support and, for each
missing cell \(c=(s,y)\notin\mathcal O_n\) with \(Q(c)>0\), let \([a_c,b_c]\) be its achievable range
(generic \([0,1]\) under 0–1 loss with an \(X\)-responsive predictor; possibly narrower under a
general bounded loss — see above). Then, **without further assumptions**,

\[
R_Q(f)\in\Big[\sum_{c\in\mathcal O_n}Q(c)\,r_f(c)+\sum_{c\notin\mathcal O_n}Q(c)\,a_c,\;\;
\sum_{c\in\mathcal O_n}Q(c)\,r_f(c)+\sum_{c\notin\mathcal O_n}Q(c)\,b_c\Big],
\]

and both endpoints are attained (sharp) given the stated achievable-range assumption. For \(a_c=0,
b_c=1\) at every missing cell (0–1 loss, \(X\)-responsive predictor) this is \([L,L+\omega_n]\) with
\(L=\sum_{c\in\mathcal O_n}Q(c)\,r_f(c)\) — the familiar generic bound — **but this specific
\(a_c=0,b_c=1\) choice is an assumption about the achievable range, not a universal fact**; for a
site-only or constant predictor the achievable range at every cell is a single point
(Proposition 2), and this interval collapses to the exact value there instead.

**Plug-in estimator (a separate object, stated separately on purpose).** Given a finite sample, the
population quantities \(r_f(c)\) above are not observed exactly; the natural **estimator** replaces
each \(r_f(c)\) with the empirical cell average \(\hat r_f(c)\) over the \(n_c\) sampled units at
that cell, giving a **plug-in identified-region estimate**
\(\big[\hat L,\hat L+\hat\omega_n\big]\) with \(\hat L=\sum_{c\in\mathcal O_n}Q(c)\,\hat r_f(c)\).
This is *not* claimed equal to the population identified region \([L,L+\omega_n]\) — it is a
point estimate of each endpoint, subject to ordinary sampling error that shrinks as each \(n_c\to
\infty\) (by the law of large numbers, \(\hat r_f(c)\to r_f(c)\) a.s. under standard regularity),
and reported without a coverage guarantee unless a separate confidence-set construction is built
(see below). Conflating \(\hat L\) with \(L\) — writing "\(=\)" between them, as the v3 draft of
this file did inside the sufficiency proof — is exactly the error a reviewer of this project
flagged and this revision corrects: **identification is about \(P\mapsto R_Q(f)\); the plug-in
formula is about estimating that map's value from \(n\) observations, and the two must never share
one "=" sign.**

### Predictor-aware endpoints (implements plan Section 6.2)

If the analyst declares an assumption-driven range \([a_c,b_c]\subseteq[0,1]\) for each missing
cell (rather than the generic \([0,1]\)), under independent-across-cell variation of the missing
conditional laws, the plug-in endpoints generalize to

\[
\hat A_{\text{lower}}=\sum_{c\in\mathcal O_n} Q(c)\,\hat r_f(c) \;+\; \sum_{c\notin\mathcal O_n}
Q(c)\,a_c,\qquad
\hat A_{\text{upper}}=\sum_{c\in\mathcal O_n} Q(c)\,\hat r_f(c) \;+\; \sum_{c\notin\mathcal O_n}
Q(c)\,b_c.
\]

`bounds_engine.py` implements this generic form plus the two exact special cases (constant,
site-only predictor) as first-class predictor types, selected explicitly by the caller — never
inferred silently — and validates that a declared predictor type is actually consistent with any
observed cell accuracies supplied (e.g. a claimed constant predictor whose observed cells
contradict the claim is rejected, not silently accepted).

## OOF (cross-fitted) predictors: which fixed \(f\) is being bounded (R05)

Everything above fixes one predictor \(f\). A 5-fold out-of-fold (OOF) evaluation in fact produces
**five** distinct fixed predictors \(f_0,\dots,f_4\) (one per fold), each evaluated only on its own
held-out test patients. Two materially different constructions are possible, and must be named
explicitly rather than left implicit:

- **Pooled descriptive fallback**: treat the union of all five folds' predictions as one flat cell-
  accuracy table and compute a single Corollary-3 bound against it, as if it came from one fixed
  predictor. This *understates* uncertainty, because the union sees far more (domain,label) cells
  than any individual \(f_k\) ever saw on its own test fold.
- **Fixed-collection with published weights** (the plan's preferred option): compute a separate
  Corollary-3 bound for each \(f_k\) using *only* fold \(k\)'s own test-set cell accuracies as
  \(\mathcal O_n^{(k)}\), then combine as \(\sum_k \pi_k\,[\text{lower}_k,\text{upper}_k]\) for a
  declared weight \(\pi_k\) (e.g. \(\pi_k=n_k/N\), fold \(k\)'s share of patients — declared before
  looking at any fold's accuracy, not chosen after). This is implemented in
  `bounds_engine.fixed_collection_accuracy_bounds` and is materially **wider** than the pooled
  fallback (each \(f_k\) individually observes roughly 48–54 of 68 lung TSS codes, not all 68), so
  any comparison to an exact site-only benchmark must use this fixed-collection bound, not the
  pooled one, to avoid overstating precision (see `results/revision_v3/predictor_bounds.csv` for
  both numbers side by side).

## CABV 2.0 decision levels

- `PATIENT-OVERLAP`: a leakage/dependence defect in a proposed split.
- `TRAIN-TEST-SITE-OVERLAP`: site familiarity is available to the model. Renamed
  `TRAIN_TEST_DOMAIN_OVERLAP` in the v3 schema — a familiarity/information finding, not
  automatically leakage.
- `LOCAL-CONTRAST-UNSUPPORTED`: at least one requested within-site contrast has a structural zero
  in \(\mathcal O_n\) (pair-specific / any-pair / all-label variants, R09).
- `TARGET-POSITIVITY-VIOLATION`: the declared target puts mass on a cell absent from \(\mathcal
  O_n\) — a sample statement (R03), not a population claim.
- `EMPIRICAL-SUPPORT-COMPLETE`: every target cell is in \(\mathcal O_n\).
- `CAUSAL-IDENTIFIABILITY-NOT-ASSESSED`: always emitted; support completeness alone does not
  establish a causal interpretation.

## Confidence intervals are not the identified interval (R15)

The plug-in interval \([\hat L,\hat L+\hat\omega_n]\) above is a point estimate of the identified
region's endpoints; it is not a confidence interval and has no stated coverage probability. A
**confidence set** for the identified region (Imbens & Manski, 2004) is a separate object that
additionally accounts for sampling variability in \(\hat r_f\) and, where relevant, in
\(\hat\omega_n\) itself; building one requires an explicit sampling model (see
`revision_v3/INFERENCE_SPEC.md`, W4) and is **not constructed in this project**.

## Default target used in the case study

When no deployment distribution is declared, the audit uses a diagnostic reference target with
positive mass on every combination of observed site and task label (`DEFAULT_DIAGNOSTIC_TARGET` in
the v3 schema). This deliberately asks whether performance could be standardized over all registry
sites and labels; it is not a declared deployment target and must not be reported as one.
