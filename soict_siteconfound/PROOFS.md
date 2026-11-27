# Full proofs for the support-aware identification results

This file holds the **complete** proofs of the two results stated in
`manuscript/theory_revised.tex` (Section 3 of `manuscript/paper.pdf`).  The paper
prints the statements in full plus a condensed sketch of each argument; the
12-page SoICT limit (excluding references) does not leave room for the full
derivations, so they live here and the manuscript points at this file.

Nothing in this file is a new claim: every statement below is the statement that
appears in the paper, verbatim, and the proofs are the arguments that were
printed in the pre-Phase-1.1 draft plus the Phase-1.1 corrections
(`FIX_SUMMARY.md`, rows "sharpness is necessary-and-sufficient" and "pairwise
width is `2*omega`").

Notation follows the paper: `P_SY` is the observed-data site--label law,
`Q` a declared target on `T`, `C(P)` the completion class,
`O = {c : P_SY(c) > 0}` the observed support, `N = {c in T \ O : Q(c) > 0}` the
target-charged null cells, `A_c = {r_f(c;K) : K in C(P)}` with
`a_c = inf A_c`, `b_c = sup A_c`, and `omega = sum_{c not in O} Q(c)`.

---

## Proposition 1 (Identification under a completion model)

**Statement (as printed).**

> *(i)* If `N = {}`, i.e. `Q(c) > 0 => P_SY(c) > 0`, then `R_Q(f;K)` is identified
> by the observed law for every fixed `f`.
> *(ii)* In general `R_Q(f;K)` is identified **if and only if** the aggregate
> missing contribution `K -> sum_{c in N} Q(c) r_f(c;K)` is constant on `C(P)`.
> Two completions disagreeing on one cell `c in N` is therefore **necessary but
> not sufficient** for non-identification: contributions from different missing
> cells can cancel.
> *(iii)* If `C(P)` is variation independent across `N` --- the achievable set of
> `(r_f(c;K))_{c in N}` is the product `prod_{c in N} A_c` --- and some
> `c* in N` has `a_{c*} < b_{c*}`, then `R_Q(f;K)` is not identified and the
> identified set has width `sum_{c in N} Q(c) (b_c - a_c)`.

**Proof.**

Split the target risk `R_Q(f;K) = sum_{(s,y) in T} Q(s,y) int l(f(x),y) dK_{s,y}(x)`
(Eq. (1) of the paper) at `N`.  A cell outside `N` either has `Q(c) = 0` and
contributes nothing, or has `P_SY(c) > 0`, in which case `C(P)` forces
`K_c = K^P_c` and its term is a functional of the observed law.  Hence

```
R_Q(f;K) = L + sum_{c in N} Q(c) r_f(c;K),    L = sum_{c in O} Q(c) r_f(c;K^P),
```

with `L` the same for all `K in C(P)`.  If `N = {}` the second sum is empty and
`R_Q(f;K) = L` is a functional of `P`, which is (i).

For (ii): all `K in C(P)` induce the same observed law by construction, so
`R_Q(f;.)` is identified exactly when it is constant on `C(P)`; since `L` is
constant, that is constancy of `sum_{c in N} Q(c) r_f(c;K)`.  The "necessary but
not sufficient" clause is the reason the converse that was asserted in the
pre-Phase-1.1 draft had to be withdrawn.  A two-cell counterexample suffices:
take `N = {c_1, c_2}` with `Q(c_1) = Q(c_2) = q` and two completions realising
cell risks `(0,1)` and `(1,0)` respectively.  They disagree on *each* cell, yet
both give `sum_{c in N} Q(c) r_f(c;K) = q`, so `R_Q = L + q` under both: the
premise of the discarded converse holds while identification does not fail.

For (iii): fix any `(r_c)_{c in N} in prod_c A_c` and pick `r != r'` in
`A_{c*}`.  Variation independence means both coordinate resets
`(..., r, ...)` and `(..., r', ...)` are realised by some `K in C(P)`, and the
two target risks differ by `Q(c*) (r' - r) != 0`, so `R_Q(f;.)` is not constant
and not identified.  The achievable aggregate is then the Minkowski sum
`sum_{c in N} Q(c) A_c`, whose supremum and infimum separate across coordinates
as `sum_c Q(c) b_c` and `sum_c Q(c) a_c`; the identified set therefore has width
`sum_{c in N} Q(c) (b_c - a_c)`.  QED

**Corollary 1 (Sharpness).**  Immediate from (iii): the interval
`[L + sum_{c not in O} Q(c) a_c, L + sum_{c not in O} Q(c) b_c]` (Eq. (2)) is
always a valid outer bound, and under variation independence with
`A_c = [a_c, b_c]` --- every `(r_c) in prod_c A_c` realised by some `K in C(P)`
--- every point of the interval is attained, so it is the sharp identified
region.  Without variation independence the product `prod_c A_c` may
over-represent what `C(P)` can realise and the interval can be strictly wider
than the identified region.  For unrestricted `[0,1]` accuracy, `a_c = 0` and
`b_c = 1`, so it reduces to `[L, L + omega]`.

---

## Theorem 1 (Pairwise identification envelope)

**Statement (as printed).**

> Fix `A` and `B`.  For every completion `K in C(P)`,
> `Delta_Q(A,B;K) in [Delta_O - omega, Delta_O + omega]` with
> `omega = sum_{c not in O} Q(c)`, so this is a valid outer bound, of width
> `2 omega` --- twice the single-model width, because `A` and `B` may move in
> opposite directions off support.  Let `S` be the achievable set of
> `(delta_c(K))_{c not in O}` over `C(P)` and `N = {c not in O : Q(c) > 0}`.
> Both endpoints are attained --- the bounds are **endpoint-sharp** for this pair
> --- if and only if `S` contains a point with `delta_c = +1` for every `c in N`
> and a point with `delta_c = -1` for every `c in N`.  Joint unrestrictedness
> `S = [-1,1]^{|T \ O|}` is **sufficient**, not necessary: the diagonal
> `{t * 1}` already meets it.  That is all it asserts: connectedness of `S` then
> *suffices* for the identified set to be the whole interval, while
> `S = {+1, -1}` attains both endpoints and nothing between.

**Proof.**

*Outer bound and width.*  Decomposing Eq. (3) at `O`,

```
Delta_Q(A,B;K) = Delta_O + sum_{c not in O} Q(c) delta_c(K),
```

and since each cell contrast `delta_c = E[I{A(x)=y_c}] - E[I{B(x)=y_c}]` lies in
`[-1,1]`,

```
| sum_{c not in O} Q(c) delta_c(K) | <= sum_{c not in O} Q(c) |delta_c(K)| <= omega.
```

This holds for every `K in C(P)`, so the inclusion holds, the interval is a valid
outer bound, and its width is `(Delta_O + omega) - (Delta_O - omega) = 2 omega`
--- twice the single-model width `omega` of Corollary 1, because a completion may
push `A` up and `B` down on the same missing cell.

*Sharpness: the necessary-and-sufficient endpoint condition.*  The identified set
of `Delta_Q(A,B;.)` is `Delta_O + { sum_{c not in O} Q(c) delta_c : delta in S }`,
so its maximum equals `Delta_O + omega` if and only if the linear functional
`delta -> sum_c Q(c) delta_c` attains the value `omega` on `S`.  Cells with
`Q(c) = 0` contribute nothing to that functional, so only `c in N` matters.  For
`c in N` the termwise bound `Q(c) delta_c <= Q(c)` is tight only at
`delta_c = 1` (because `Q(c) > 0`), and a sum of termwise bounds is tight only
when every term is tight.  Hence the maximum is attained exactly when some
`delta in S` has `delta_c = 1` for every `c in N`.  The argument for the minimum
is symmetric with `delta_c = -1`.  Both endpoints attained is precisely the
stated condition, which is therefore necessary as well as sufficient.  QED

**Remark (endpoint sharpness is not interval identification).**  The condition
above characterises attainment of the two *endpoints*, nothing more.  The
identified set is the image `Delta_O + f(S)` of the linear functional
`f(delta) = sum_{c not in O} Q(c) delta_c`.  If `S` is connected then `f(S)` is
connected in `R`, hence an interval, so endpoint attainment upgrades to the full
interval `[Delta_O - omega, Delta_O + omega]`; convexity of `S` (as in the
variation-independent product `prod_c A_c` of Corollary 1) is one sufficient
case.  Connectedness is **sufficient, not necessary**: with `Q = (1/2, 1/2)` the
disconnected set `S = {(t, 1) : t in [-1,1]} union {(t, -1) : t in [-1,1]}` has
image `f(S) = [-1, 1]`, the whole interval.  What fails without some such
condition is the upgrade itself: for `S = {+1, -1}` (the two antipodal vertices
only) both endpoints are attained, yet
`Delta_O + f(S) = {Delta_O - omega, Delta_O + omega}` is a two-point set and no
interior value is identified.  The manuscript therefore claims **endpoint
sharpness**, and the reported object stays an *outer envelope* for decisions --
which is conservative in the right direction, since a decision rule that abstains
unless the whole envelope clears a margin is not helped by interior points.

**Remark (value versus attainment).**  If one only asks for the *supremum's
value* rather than its attainment, replace `S` by its closed convex hull: the
supremum of a linear functional is unchanged by taking the closed convex hull,
while attainment may require the hull.

**Remark (why the hypercube claim was too strong).**  The pre-Phase-1.1 draft
asserted that the envelope is sharp "exactly when" the achievable contrast set is
the whole hypercube `[-1,1]^{|T \ O|}`.  That is sufficient but not necessary:
the one-dimensional diagonal `{t * 1 : t in [-1,1]}` contains `+1` and `-1`, so
it attains both endpoints while being a measure-zero subset of the hypercube.
The corrected statement asks only for the two endpoint points to be achievable.

**Remark (restrictions shrink `S`).**  Any structure linking `A` and `B` off
support --- a shared backbone, nested features, a bounded disagreement rate ---
removes points from `S` and can destroy the endpoint condition; the interval
remains a valid outer bound but need not be sharp.  The engine also accepts a
disagreement ceiling `rho`, reporting `[Delta_O - rho*omega, Delta_O + rho*omega]`.

---

## Fold-aggregated estimand (cross-validated collections)

An out-of-fold protocol does not evaluate one pair five times; it evaluates a
collection `(A_k, B_k)`, where predictor `k` was trained without fold `k`.  The
estimand is

```
Delta = sum_k pi_k Delta_{Q,k}(A_k, B_k),    pi_k = n_k / N,
```

with the *same* declared `Q` in every fold and support `O_k` taken from the
fold-`k` test records.  Theorem 1 applies within each fold, giving
`[L_k, U_k] = [Delta_{O_k} - omega_k, Delta_{O_k} + omega_k]`.  Because `Delta`
is a fixed convex combination (the weights `pi_k` are set by fold sizes, not by
outcomes), the envelopes combine termwise:

```
L = sum_k pi_k L_k,    U = sum_k pi_k U_k,    U - L = 2 * sum_k pi_k omega_k.
```

Since each `O_k` omits cells that other folds observe, `sum_k pi_k omega_k >= omega`,
where `omega` is the missing mass of the pooled support.  Pooling the folds first
therefore reports a smaller missing mass *for a different estimand*; the two must
not be mixed in one table.  This is what
`soict_siteconfound/pairwise_bounds_engine.py::fold_aggregated_pairwise_bounds`
implements, and the TCGA-Lung audit reports `sum_k pi_k omega_k = 0.627938`
against a pooled registry missing mass of `0.500`.

---

## Where these are exercised in code

| Result | Implementation | Test |
|---|---|---|
| Prop. 1 (i)/(iii), Cor. 1 | `cabv/bounds.py`, `pairwise_bounds_engine.compute_pairwise_bounds` | `test_pairwise_bounds.py` |
| Thm. 1 outer bound, width `2*omega` | `pairwise_bounds_engine.compute_pairwise_bounds` (`'width' = 2 * missing_mass * rho`) | `test_pairwise_bounds.py` |
| Fold-aggregated estimand | `pairwise_bounds_engine.fold_aggregated_pairwise_bounds` | `test_pairwise_bounds.py` |
| Decision rule / dominance graph | `pairwise_bounds_engine.decide_pairwise`, `build_dominance_graph` | `test_pairwise_bounds.py` |
