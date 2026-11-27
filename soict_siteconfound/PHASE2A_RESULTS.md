# PHASE 2A — RESULTS

**Protocol:** `phase2a-missing-support-v2.2`, config SHA256
`dcd6f1e28b56a554fad4aa8d1951094b39756c2237627b32bfc2f31337cd0f8a`
**Run:** `run_phase2a_driver.py --mode confirm`, L1 seeds 0–199, L2 seeds 0–99, single worker,
local CPU. 1549.1 s CPU (0.430 CPU-hours of the 8 CPU-hour cap), 632 MB peak RSS.
**Artifacts:** `results/phase2a/confirm_report.json`, `results/phase2a/confirm_aggregated.csv.gz`,
`results/phase2a/h2_uncertainty.json`, `results/phase2a/run_history.json`
**Reading rule:** every label below is the one declared in PHASE2A_PROTOCOL.md §7 before the run.
Nothing here is upgraded past the label the data supports.
**Revision (second author review, 2026-09-13):** four issues fixed after the first draft of this
document — an overclaimed safety statement, a scope/denominator mismatch between two adjacent
numbers, a declared-but-unimplemented uncertainty analysis, and (found while re-checking that
analysis) a bootstrap estimand bug in the analysis's own first draft. See FIX_TRACKER.md
P30a–P30d and `results/phase2a/h2_uncertainty.json`.

---

## H1 — the identity (fixed $\omega$): holds

0 disagreements in **1,629,000** comparisons between the support-aware rule and
standardized-at-exactly-$t_\omega$. This is a verification line. It is evidence that the code
implements the algebra, and it is **not** evidence for the method.

It did not hold on the first attempt: 30 of 26,064 comparisons disagreed in the profiling smoke
run, all of them exact ties at the threshold resolved differently by the two algebraic forms in
IEEE double. Amendment v2.2 declares the tie convention; see FIX_TRACKER.md P29.

## H2 — the experiment (varying $\omega$): the adaptive rule does not beat the family

36 heterogeneous-$\omega$ condition blocks (4 layers × 3 values of $\rho$ × 3 predictor pairs).

| Label (declared in §7) | violation given decided | unconditional violation |
|---|---|---|
| coincides with a fixed threshold's point | 0 | 5 |
| non-dominated **and distinct** | 4 | 4 |
| dominated | 16 | 27 |
| strict improvement | **0** | **0** |
| unavailable (adaptive rule declared nothing → NA) | 16 | — |

The four non-dominated-and-distinct blocks are `constructed_gap_pair` at $\rho=0.8$, in all four
layers: the adaptive rule resolves 4–5 % of comparisons with a zero margin-violation rate, and no
fixed threshold reproduces that pair exactly. Per §7 this is reported as **not dominated and
distinct** — it is *not* a claim that the fixed-threshold family cannot reach that point in
general, and it is not a strict improvement.

**There is no condition in which the adaptive rule strictly improves on the family.**

**The four-way label above stays exactly the one declared in §7, computed from point estimates on
this realized grid — it is not re-derived below.** §1 separately declares uncertainty on the
*difference* in metrics between rules, by seed-level cluster bootstrap; `phase2a_h2_uncertainty.py`
replays the same seeds under the same config, restricted to heterogeneous-$\omega$, and reports a
paired bootstrap CI for support-aware against $t=0$ (the fixed rule used throughout this document)
in every one of the 36 blocks (`results/phase2a/h2_uncertainty.json`). A first draft of that
bootstrap bootstrapped $\mathrm{nanmean}(a_{idx}-b_{idx})$ per replicate — subtracting before
averaging, so any seed where either rule has no value drops from *both* sides at once — which is
not the estimand the two operating-point means above are each computed as (a mean over that rule's
own contributing seeds); it produced numerically wrong CIs, corrected in FIX_TRACKER.md P30d.

For the four non-dominated-and-distinct blocks (`constructed_gap_pair`, $\rho=0.8$, all four
layers), the corrected 95 % CIs: $t=0$'s resolution advantage over support-aware is roughly
$[0.92, 0.97]$ across the four layers, excluding 0 in $t=0$'s favor; support-aware's
violation-given-decided advantage over $t=0$ is roughly $[-0.21, -0.14]$, excluding 0 in
support-aware's favor. Two caveats on what that does and does not license: these intervals are
**pointwise**, one comparison at a time against a single fixed rule ($t=0$) — not a simultaneous
test over the whole fixed-threshold family or every condition, and no correction for testing 36
blocks is applied. And a CI excluding 0 for $t=0$ shows $t=0$ is not dominated by support-aware
here; it is **not** a demonstration that support-aware is non-dominated by the *whole* family —
absence of a shown dominance is not proof of non-dominance. The label above already states the
narrower, correct claim (non-dominated *on this realized grid*, checked against every fixed
threshold by point estimate); the CI adds that the specific gap against $t=0$ is unlikely to be
bootstrap noise, nothing more.

## The trade-off, which is the headline

Under heterogeneous masking the support-aware rule is close to silent, and correct when it speaks:

| condition (L1) | rule | resolution | violation \| decided | sign error |
|---|---|---|---|---|
| $\rho=0.0$, `refit_pair` | support-aware | 0.000 | NA | 0.000 |
| | standardized, $t=0$ | 1.000 | 0.963 | 0.226 |
| $\rho=0.4$, `bio_vs_site` | support-aware | 0.001 | 0.000 | 0.000 |
| | standardized, $t=0$ | 1.000 | 0.030 | 0.030 |
| $\rho=0.8$, `bio_vs_site` | support-aware | 0.531 | 0.000 | 0.000 |
| | standardized, $t=0$ | 1.000 | 0.000 | 0.000 |
| $\rho=0.8$, `constructed_gap_pair` | support-aware | 0.043 | 0.000 | 0.000 |
| | standardized, $t=0$ | 1.000 | 0.193 | 0.193 |

Across every heterogeneous-$\omega$ condition, support-aware has **no observed** sign or margin
violations in this run. That claim needs the L1/L2 distinction, not a blanket "safe":

- **Layer 1** (analytic oracle, exact cell probabilities): zero violations here is an algebraic
  consequence of the envelope — if the bound's assumptions hold and the cell expectations are
  exact, a decision cannot have the wrong sign or an insufficient margin, by construction. Its
  containment rate is 1.000, as the algebra requires.
- **Layer 2** (finite plug-in estimates): zero violations here is an **empirical observation on
  these 100 seeds**, not a guarantee for every finite sample or every DGP. Its containment rate on
  the heterogeneous-$\omega$ conditions is **0.9969**, i.e. the plug-in envelope failed to contain
  the true contrast in roughly 0.3 % of Layer-2 comparisons — those misses did not happen to
  produce a wrong-sign or insufficient-margin decision in this grid, but nothing in the design
  rules that out in general.

It pays for the no-observed-violations record by abstaining on **84.3 %** of the heterogeneous-
$\omega$ comparisons whose oracle gap really does exceed $\delta$ (mean over the 32 of 36
heterogeneous-$\omega$ condition blocks with a contributing seed; 4 blocks have none, because
support-aware decided nothing at all there). For scale: pooled across **every** masking family in
the grid (random_k, stress_extreme, stress_adverse_sign, structural, heterogeneous_omega — most of
which are stress-test constructions, not the H2 comparison), the same unresolved rate is 91.4 %
over 552 conditions; that pooled number is reported here only to show it is not wildly different
from the heterogeneous-$\omega$-only figure, and it should not be read as a heterogeneous-$\omega$
statistic.

Per §7 that abstention is reported as a **cost in lost decision capacity**, not as
over-conservatism: calling it avoidable would require exhibiting a valid tighter bound under the
same information and assumptions, and none is claimed here.

## The primary objective, and why it disagrees with the trade-off

Expected regret at $c=0.5$ (the pre-declared primary objective, with regret
$=\mathrm{Acc}(\text{best})-\mathrm{Acc}(\text{chosen})$ and abstention charged $c\,|\Delta_{\text{true}}|$)
prefers a fixed threshold in **all 36** blocks; $t^\*=0$ wins in 32 of them, $t^\*\in\{0.01,0.02,0.03\}$
in the four $\rho=0.8$ `constructed_gap_pair` blocks.

The reason is visible in the definitions, and it is the reason §7 forbids concluding from the
scalar alone. Regret is magnitude-weighted: a decision with the correct sign but an insufficient
margin costs **nothing**, while abstaining on a large true gap costs $0.5\,|\Delta_{\text{true}}|$.
The fixed thresholds make their errors on comparisons where $|\Delta_{\text{true}}|$ is small and
therefore cheap; the adaptive rule abstains where the gap is large and therefore expensive. The
two declared metrics genuinely disagree, and both are reported.

$t^\*$ is chosen **in hindsight on this run's evaluation data**. It is a deliberately generous
baseline, not a policy anyone could deploy without a calibration step.

## Secondary objective

"Minimum margin-violation rate subject to resolution $\ge 0.5$" is **feasible** in every block
(status `ok` in all 36), so no INFEASIBLE/NA case arose. It is a secondary analysis and is
hindsight-selected in the same way.

## Containment

Reported above alongside the safety claim it qualifies. Restated for completeness, scoped to
heterogeneous-$\omega$: Layer 1 (analytic oracle, deterministic envelopes) containment 1.000, as
the algebra requires; Layer 2 (plug-in estimates, finite evaluation samples) containment 0.9969.
The Layer-2 number is a finite-sample frequency on these seeds, and no probabilistic coverage
statement is attached to a plug-in envelope. Containment varies by masking family (0.988–1.000
across the five families in this grid); the number relevant to H2 is the heterogeneous-$\omega$
one above, not a grid-wide average.

## NA discipline

Conditional metrics are NA when a rule declared nothing, never 0. Of 3264 rule × condition rows for
the four named rules: `violation_rate_given_decided` is `ok` in 1330, `NA_no_seed_declared` in 1796,
`NA_too_few_contributing_replicates` in 138 (fewer than 10 % of seeds contributed, so the bootstrap
interval is withheld and the count is reported instead).

## What this does not say

- It says nothing about real encoders, real cohorts, or the manuscript's datasets: this is a
  controlled simulation with a known oracle.
- It does not show the adaptive rule is "safe" in general — only that it produced no observed
  sign or margin violations on these evaluated conditions, with the Layer-1/Layer-2 distinction
  above. It is not shown to be useless either: it is quiet, and it loses the pre-declared regret
  comparison to a hindsight-tuned fixed threshold.
- No claim of unreachability follows from "non-dominated", per §7.
- The four-way classification is the point-estimate one declared in §7, on the realized grid; it
  is not re-derived from the bootstrap. The bootstrap (`h2_uncertainty.json`, per the uncertainty
  analysis §1 declares) adds a pointwise, non-simultaneous CI for one specific comparison
  (support-aware vs $t=0$) in every block — it does not upgrade the label to a general dominance
  ranking of the two rule families, and absence of a shown dominance against $t=0$ is not proof
  of non-dominance against the whole fixed-threshold family.
