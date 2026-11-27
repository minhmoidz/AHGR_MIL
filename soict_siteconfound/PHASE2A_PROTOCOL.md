# PHASE 2A — PRE-REGISTERED PROTOCOL (v2.2)
## Controlled simulation with deliberately missing support

**Status:** frozen, **not run** at the time of freezing. Execution, when it happens, is logged in
`results/phase2a/run_history.json` against the config hash below; this document is not edited to
record it.
**Version:** v2.2, 2026-09-13. Supersedes v2.1 (`3d508743bdd2ee7b51924b9a457d8a4fff49873f292916bc6c01a67ed07d6216`),
v2 (`2214815bfd35d64a41d14ee55e3571913e720d5dc39994c5221c55c495cbc6cf`)
and v1 (`31c1a5793fae0348bf0973885ce70033b390e56c089e6cc46062cd5ebf095539`).
**Config:** `phase2a_config.json`
**Config SHA256:** `dcd6f1e28b56a554fad4aa8d1951094b39756c2237627b32bfc2f31337cd0f8a`
**Freeze guard:** `test_phase2a_protocol.py`
**Oracle evidence:** `phase2a_oracle_check.py` → `results/phase2a/oracle_validation.json`

v2.1 changed four **interpretation** statements and the compute budget. v2.2 adds the **tie
convention** for the decision rules, which v2.1 left underspecified and which the profiling run
exposed. The DGP, the cell set $F$, the seeds, the masks, the target, $\delta$, the metrics and the
objectives are **unchanged** from v2. Changes v1 → v2 → v2.1 → v2.2 are listed in §12.

---

## 0. Why the design is frozen before the run

The risk in Phase 2A is not, as in Phase 1, that the artifacts do not support the prose. It is
that the experiment is ours to design, so a favourable result can be manufactured through the
data-generating process, the masks, the baseline threshold, or the abstention accounting.
Freezing design and interpretation in advance is what makes a positive result worth anything —
and what makes a null result publishable rather than embarrassing.

---

## 1. What is algebra and what is an experiment

For a **fixed** $\omega<1$, with $\widehat\Delta_{\mathrm{std}}=\bar\Delta_{\mathcal O}/(1-\omega)$,
the support-aware rule $\bar\Delta_{\mathcal O}-\omega>\delta$ (or $\bar\Delta_{\mathcal O}+\omega<-\delta$) is **identically**

$$\left|\widehat\Delta_{\mathrm{std}}\right|>t_\omega,\qquad t_\omega=\frac{\delta+\omega}{1-\omega}.$$

This is an identity, not an empirical claim, and it is checked the way identities are checked:

**H1 — verification (fixed $\omega$).** Support-aware and standardized-at-exactly-$t_\omega$ produce
**identical decisions**, comparison by comparison. Tested by **exact decision equality**, never by
a bootstrap interval: a confidence interval neither establishes nor refutes an identity. A failure
here is an implementation bug or an estimand mismatch — it is fixed and logged, **not** reported as
a scientific finding.

**Tie convention for the rules (v2.2).** Every rule declares with a **strict** inequality, so a
statistic sitting exactly *on* its threshold **abstains**. This must hold in both algebraic forms,
or the identity above holds on paper and fails in the code: in IEEE double, $\bar\Delta_{\mathcal O}$
can land one ulp above $\delta+\omega$ while $\bar\Delta_{\mathcal O}/(1-\omega)$ rounds to exactly
$t_\omega$. The profiling run of 2026-09-13 hit this 30 times in 26{,}064 comparisons, all at
$n_{\text{per cell}}=25$, where the estimate lattice $1/(16n)$ and $\delta+\omega$ coincide exactly.
A decision therefore requires the statistic to exceed its threshold by more than
$\texttt{tie\_tolerance}=10^{-12}$ — eight orders of magnitude below the coarsest achievable
spacing $1/(16\cdot400)=1.5625\times10^{-4}$, so it can fire only on an exact tie and never on a
genuine margin. Ties abstain rather than decide, which lowers the resolution rate of *every* rule
including the adaptive one, so the convention cannot manufacture an advantage for it.

**H2 — the experiment (varying $\omega$).** When $\omega$ varies across the comparisons in one
reported set, support-aware applies a **per-comparison adaptive threshold**, and it is therefore
*not* a point on any single fixed-threshold curve. The question is whether that adaptive operating
point is dominated, dominating, or non-dominated with respect to the frontier traced by the
fixed-threshold family over the *same* comparisons. Uncertainty is computed on the **difference in
metrics** between rules, by seed-level cluster bootstrap.

### Question Phase 2A answers

> How much does knowing the missing target mass constrain a ranking decision, and how much
> decision capacity does that cost?

### Question it does not ask

> Does the proposed rule beat the baselines?

§7 pre-commits to the sentences written under every outcome, including "no advantage".

### Threshold family, stated completely

Evaluation points for the fixed-threshold family: the grid $t\in\{0.00,0.01,\dots,0.50\}$,
**plus the exact $t_\omega$ values realised in the condition** (which do not generally land on a
0.01 grid), **plus $t=0$**, **plus $t=\infty$**, the latter being exactly the `always_abstain`
rule. Reporting a family without its endpoints hides the trade-off.

`standardized_best_in_family` picks $t^\*$ **with knowledge of the results**, minimising a declared
objective (primary: expected regret at $c=0.5$; secondary: margin-violation rate subject to
resolution $\ge0.5$). It is optimal **only within the fixed-threshold family and only for that
objective**. It is not an upper bound over all policies and is not described as one.

---

## 2. Two evaluation layers, never merged

### Layer 1 — missing support in isolation (no sampling error)

Cell accuracies are **exact**, not Monte Carlo. For a fit $(w_{\mathrm{bio}},w_{\mathrm{site}},b_0)$:

$$P(\hat y=1\mid s,y)=\Phi\!\left(\frac{m}{\sqrt2\,\lVert w_{\mathrm{bio}}\rVert}\right),\quad
m=w_{\mathrm{bio},1}\,b\,(2y-1)+w_{\mathrm{site},s}\,\sigma_{\mathrm{site}}+b_0,$$

because $x_{\mathrm{bio}}\mid(s,y)\sim\mathcal N(b(2y-1)e_1,2I_4)$ and the site block is deterministic.

**Degenerate branch.** If $\lVert w_{\mathrm{bio}}\rVert=0$ the statistic is deterministic: predict 1
iff $m>0$, so the cell accuracy is $0$ or $1$ with no Gaussian smoothing. The implementation branches
on $\mathrm{sd}=0$ rather than dividing.
**Tie convention.** $z>0$ predicts class 1; $z=0$ predicts class 0 (sklearn's binary `predict`).
With $\lVert w_{\mathrm{bio}}\rVert>0$ the tie has probability zero; in the degenerate branch it
decides the cell, so it is declared rather than left implicit.

**Evidence, as an artifact.** `phase2a_oracle_check.py` writes
`results/phase2a/oracle_validation.json`: 144 cells (3 seeds $\times$ 3 $\rho$ $\times$ 16 cells)
against 25 000 patches per cell, **max absolute deviation 0.010, max $|z|=2.85$** — within Monte
Carlo noise — plus six degenerate/tie checks, all passing. The number lives in the artifact, not
only in this prose.

**What Layer 1 reports about the bound:** *deterministic containment*. With the true contrast known
exactly, the envelope either contains it or does not; this is a validity check, not a probability
statement.

### Layer 2 — finite evaluation data

Cell expectations are replaced by paired sample means at $n_{\text{per cell}}\in\{25,100,400\}$.

**No probabilistic coverage guarantee** attaches to the plug-in envelope, and it is never called a
confidence set. The *frequency of containment across seeds* may be reported as a **descriptive
diagnostic, labelled as such**. Coverage guarantees remain with the Clopper–Pearson module under
its own assumptions. (The v1 blanket prohibition on the word "coverage" was too wide: it would
have banned reporting Layer-1 containment, which is a fact about the bound.)

### Pooled weights — the balanced-design trap

Layer 2 draws **equal $n$ per cell**. A raw mean over that sample is *not* the observational pooled
quantity, because the observational site–label distribution is imbalanced. The pooled baseline is
therefore defined against the analytic observational law

$$P_{\mathrm{obs}}(s,y)=\tfrac18\,p_{s,y},\qquad P(y=1\mid s)=\tfrac{1+\rho}2 \text{ if } s \text{ odd, else } \tfrac{1-\rho}2,$$

renormalized over the observed cells after masking, and implemented as importance weights on the
equal-$n$ sample. In Layer 1 the same weights are applied to the exact cell contrasts. A raw
average over a balanced sample will not be reported under the name "pooled".

---

## 3. Contrasts come from models and data, never from assumed $\delta_c$

Missing-cell contrasts are **not** drawn as independent uniforms on $[-1,1]$: that would assume the
joint unrestrictedness which makes the envelope look tight, testing an assumption instead of a
method. Generate $S,Y,X$, train, **freeze** the predictors, and let the cell contrasts be whatever
the mechanism produces.

**Pairs are named by mechanism, not by the regime they are hoped to occupy**, and the realised
distribution of true gaps is reported for each:

| Pair | Mechanism | True gap |
|---|---|---|
| `identical` | the same fit used twice | $0$ identically — any declaration by any rule, ours included, is an error |
| `refit_pair` | refit on a bootstrap resample of the training rows | **not assumed** near-tie; reported |
| `bio_vs_site` | feature subset (biology-only vs site-exploiting) | sign depends on $\rho$; reported |
| `regularization_pair` | $C=1.0$ vs $C=0.01$ | **not assumed** large or even positive; reported |
| `constructed_gap_pair` | $B$ = $A$ with its prediction inverted on a declared cell set $F$ | $\sum_{c\in F}Q(c)\,(2\,\mathrm{acc}_A(c)-1)$, known exactly per fit from the oracle; **not assumed** to clear $\delta$ |

No resampling scheme or hyperparameter is adjusted until a pair reaches a desired regime.
`constructed_gap_pair` is the pair designed to carry a large signal, **defined from the DGP in
advance** with $F=\{$site-0, site-1$\}\times\{0,1\}$, so that "abstain everywhere" cannot look
costless.

**The gap is known, not guaranteed.** With $Q(F)=4/16$,

$$\Delta \;=\; \sum_{c\in F}Q(c)\,(2\,\mathrm{acc}_A(c)-1) \;=\; 0.25\,\bigl(2\,\overline{\mathrm{acc}}_{A,F}-1\bigr),$$

so clearing $\delta=0.01$ needs $\overline{\mathrm{acc}}_{A,F}>0.52$ — **not** merely
$\overline{\mathrm{acc}}_{A,F}>0.5$. What the construction guarantees is that $\Delta$ is
**computable exactly for each trained predictor** through the analytic oracle. The pilot found
positive-margin cases (means $0.128$ at $\rho=0$, $0.113$ at $\rho=0.4$, $0.051$ at $\rho=0.8$;
minimum $0.0205$ over the 60 profiling fits; see
`results/phase2a/oracle_validation.json` → `constructed_gap_pair_feasibility`), and the margin
visibly shrinks as $\rho$ grows. **It is not assumed that every confirmatory seed clears
$\delta$**: the realised per-seed gap is computed and reported, and comparisons are never filtered
on it. $F$, the hyperparameters and the seeds stay as frozen in v2; none of them is adjusted to
enlarge the gap.

**$B$ is implementable without label access.** $F$ contains **both labels at site 0 and at site 1**,
so $B$ is a function of $(x,\text{site})$ alone — invert $A$'s prediction on every example whose
site is 0 or 1. No true label is read at prediction time, so $B$ is a legitimate predictor and not
an oracle in disguise.

### Mask families — reported separately, never pooled

`random_k` ($k\in\{1,2,3,4\}$, 50 draws, mask RNG stream); `stress_extreme`; `stress_adverse_sign`;
`structural` (declared blocks: sites $\{0,1\}$ and $\{0,1,2,3\}$, label 1 removed — fixed here, not
chosen per seed); `heterogeneous_omega` (one reported set = 12 comparisons: four each at
$\omega=1/16,2/16,4/16$, uniform weights).

Stress masks are adversarial by construction and are **labelled as such in every table**. Ties in
the stress rankings are broken by **ascending cell id, deterministically, never at random**.

---

## 4. Target

**Primary and only scientific target: $Q(c)=1/16$, fixed before masking and never recomputed.**

The v1 "second target" is demoted to an **identity check**: with equal $n$ per site and labels
uniform within site, a site marginal computed *before* masking equals $1/16$ per cell, so the two
targets coincide; computing it *after* masking would make the target depend on the mask and stop
isolating missing support. The check asserts the equality and reports nothing further. No new
target is invented merely to add a condition.

---

## 5. Metrics

**Primary error metric — margin violation, given decided.** A declaration $A\succ B$ is a violation
if $\Delta_{\text{true}}\le\delta$; a declaration $B\succ A$ is a violation if
$\Delta_{\text{true}}\ge-\delta$. This **includes** wrong-sign declarations **and** right-sign
declarations that do not clear the margin. Two named sub-rates are reported:
**sign error** (declared ordering contradicts the true sign) and
**right sign, insufficient margin** (correct direction, $\lvert\Delta_{\text{true}}\rvert\le\delta$).

**NA discipline.** In a replicate where a rule declares nothing, every "$\mid$ decided" metric is
**NA, not $0\%$**. NA replicates are counted and reported next to the rate, never silently dropped —
including inside the bootstrap, where each interval carries the number of contributing replicates,
and where fewer than 20 of 200 declaring seeds means the interval is reported as NA and only the
unconditional metric is interpreted. Every rate is **also** reported unconditionally (all
comparisons in the denominator), so a rule that never declares still has a defined value.

**Other metrics.** Resolution rate; Layer-1 deterministic containment; Layer-2 containment
frequency (descriptive); regret $=\mathrm{Acc}(\text{best})-\mathrm{Acc}(\text{chosen})$ with
abstention charged at $c\cdot\lvert\Delta_{\text{true}}\rvert$, $c\in\{0,0.5,1\}$, **headline
$c=0.5$**.

> $0.5\lvert\Delta_{\text{true}}\rvert$ is the **expected regret of choosing at random between the
> two models**. It is **not** the operational cost of deferring a decision and will not be presented
> as one. $c=0$ and $c=1$ are sensitivity bounds; $c=0$ is never the headline, since free abstention
> makes "always abstain" optimal by construction.

**Primary outcome:** the (resolution rate, margin-violation rate) operating points — the
fixed-threshold frontier, with the $\omega$-adaptive rule shown as its own point, per condition.
Regret is reported **alongside** that trade-off; no conclusion is drawn from the scalar regret alone.
**FSR alone is not a criterion.**

**How the adaptive point is classified.** Exactly one of four labels, per condition:

| Label | Meaning |
|---|---|
| **coincides** | same resolution rate *and* same margin-violation rate as some fixed threshold |
| **non-dominated and distinct** | dominated by no fixed threshold, and different from every fixed-threshold operating point |
| **dominated** | some fixed threshold is at least as good on both metrics and strictly better on one |
| **strict improvement** | no worse than every fixed threshold on both metrics, strictly better than all of them on at least one |

A point sitting exactly **on** the family's frontier is also non-dominated. "Non-dominated" is
therefore never rewritten as "reaches a point the fixed-threshold family cannot reach" — that
stronger sentence requires *non-dominated and distinct* or *strict improvement*.

---

## 6. What counts as one independent observation

Replication unit: the **seed** = (dataset replicate, training run). Analysis seeds 0–199 (Layer 1)
and 0–99 (Layer 2). Masks, targets and weighting schemes are **design variation**, not independent
cohorts: average over masks within a seed, then bootstrap **across seeds** (cluster, 2 000
resamples, 95%).

RNG streams are constructed by `SeedSequence(entropy=20260913, spawn_key=(stream_index,))` spawned
per seed, with disjoint streams for training (0), training resampling (1), evaluation (2), masks (3)
and bootstrap (4). No stream is reused across roles.

Implementation is pinned in the config: `LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000,
fit_intercept=True, penalty="l2")`, **no preprocessing** (raw generator features), training resample
= nonparametric bootstrap of training rows, `PYTHONHASHSEED=0`, no salted `hash()` for grouping.

---

## 7. Interpretation rules, fixed before any run

| Outcome | What gets written |
|---|---|
| **H1** decision equality holds | A verification line. Not evidence for the method. |
| **H1** fails | Implementation bug or estimand mismatch: fix, log in the run history, re-run. Never reported as a finding. |
| **H2** adaptive point **dominated** | "The $\omega$-adaptive threshold is dominated by a fixed threshold on these conditions; knowing $\omega$ did not buy an operating point worth having." |
| **H2** adaptive point **coincides** | "The adaptive operating point is one a fixed threshold also reaches; $\omega$ selected it without tuning, but it bought no otherwise unavailable point." |
| **H2** adaptive point **non-dominated and distinct** | Report that it is not dominated *and* differs from every fixed-threshold point, **and** the resolution-rate cost. Not upgraded to a claim of strict improvement. |
| **H2** adaptive point **strict improvement** | Report, and state plainly that the baseline used a hindsight-chosen $t^\*$, so the comparison was already generous to it. |
| No condition separates | "Support-awareness confers no error-rate advantage beyond the choice of an operating point; its contribution is that $\omega$ selects that point **without tuning on the evaluation data**." An acceptable headline. |
| `identical`: any rule declares at a nonzero rate | A failure **of that rule, including ours**. |
| `constructed_gap_pair`: a rule abstains where the oracle gap exceeds $\delta$ | Report the **unresolved rate among those comparisons** as a cost in lost decision capacity — **not**, by itself, as evidence of over-conservatism. |

**Abstention is not automatically a defect.** If the information on the observed support is
compatible with both orderings, abstaining is the *correct* behaviour even though the oracle knows
which model is better. Conservatism is called **avoidable** only when a valid tighter bound, under
the **same** observed information and the **same** assumptions, resolves that comparison — and the
bound is exhibited. Otherwise the unresolved comparison is the price of the information available.

**Hindsight threshold.** Wherever $t^\*$ appears it is labelled as selected in hindsight on the
evaluation data of the run, under the primary objective **expected regret at $c=0.5$**. The
secondary selection (minimum margin violation subject to resolution $\ge0.5$) is reported as
**INFEASIBLE/NA** on any condition where no threshold satisfies the constraint; the constraint is
never relaxed to manufacture a selection. Neither is a policy deployable without a calibration step.

**Publication rules.** Every condition in the config is reported. Nothing is dropped or added after
unblinding, $\delta$ stays $0.01$, masks are not re-selected. If the result is null, §5.1 keeps its
present framing and the null is stated in the contribution sentence rather than buried.

---

## 8. Compute plan

**Step 1 — profiling and feasibility.** Seeds **9000–9019**, disjoint from the analysis seeds.
Measures wall-clock, peak memory, implementation errors **and** the feasibility of the constructed
gap. **Budget: at most 1 CPU-hour**, separate from the confirmatory budget. Selecting or amending
any rule, threshold, metric or condition on the basis of a decision metric computed on these seeds
is forbidden; no decision rule is evaluated on them at all.

**Step 2 — confirmatory run.** Estimate the full grid from Step 1, then run on **local CPU, at most
4 workers, at most 8 CPU-hours**. No GPU, no paid cloud. **Total planned budget: 9 CPU-hours.**
**If the estimate or the realised cost exceeds the budget, stop and return to the authors** —
conditions are not cut unilaterally, and seeds are not reduced on the quiet.

**Accounting.** Profiling already executed counts against the 1 CPU-hour cap wherever a log exists.
Work for which no measurement exists is recorded as **NOT MEASURED**; it is never converted into an
estimate presented as a verified number.

**"Run once"** means one confirmatory analysis at the frozen config hash. Resuming, re-running for
reproducibility, and fixing technical bugs are allowed and recorded in a run history. Changing the
design after seeing results is not.

### Pilot history — what has already been looked at

The pilot was **not** purely technical, and describing it that way would be false. The record:

1. **Before any gap was computed**, v2 froze the DGP, $F$, the inversion mechanism, the
   hyperparameters, the seeds, the masks, the target and $\delta$ (hash `2214815b…`). $F$ was
   declared before any feasibility number existed.
2. **Then** the `constructed_gap_pair` true gaps were computed on the **analysis seeds 0–19**
   through the L1 oracle: means $+0.1282$ / $+0.1131$ / $+0.0514$ at $\rho=0/0.4/0.8$, minima
   $+0.1249$ / $+0.1019$ / $+0.0251$, share of seeds with gap $\le\delta$ equal to $0$ in all
   three. **That was a peek at confirmatory seeds** and it broke the exploratory/confirmatory
   separation. It is disclosed, not erased.
3. **Immediately after**, the same check was re-run on the **profiling seeds 9000–9019** and saved
   as the artifact quoted in §3.

**Consequence of both observations: none.** $F$, the hyperparameters, the seeds, the masks, the
target, $\delta$ and the objectives were not changed afterwards; only documentation changed — and
in v2.1 the incorrect "guaranteed $>\delta$" wording was removed.

**Still unseen at freeze time:** no decision rule has been evaluated on any seed, analysis or
profiling. No resolution rate, margin-violation rate, sign-error rate, containment frequency or
regret exists for any rule under this protocol.

**Residual limitation:** the true-gap statistic of `constructed_gap_pair` on analysis seeds 0–19 is
no longer unseen. The seeds are kept unchanged by author instruction; the gap is an analytic
function of the trained predictor rather than an outcome metric, but the peek is a real weakening of
the pre-registration for that one quantity and is reported as such.

**Forward rule:** no element of the design is adjusted on the basis of confirmatory results.

---

## 9. Theory clarification folded in before the freeze

Theorem `thm:pairwise`'s iff characterises attainment of the **two endpoints**; the manuscript says
**endpoint-sharp**. Connectedness of $\mathcal S$ is stated as a **sufficient** condition for the
identified set to be the whole interval — not a necessary one. It is not necessary: the disjoint
union $\{(t,1)\}\cup\{(t,-1)\}$, $t\in[-1,1]$, is disconnected yet its image under
$\delta\mapsto(\delta_1+\delta_2)/2$ is all of $[-1,1]$. What fails without some such condition is
the *upgrade itself*: $\mathcal S=\{\pm\mathbf 1\}$ attains both endpoints and nothing between.
Applied to `theory_revised.tex`, `abstract_revised.tex`, `paper.tex`, `PROOFS.md`; guarded by
`test_two_point_achievable_set_attains_endpoints_but_not_interior`.

For Phase 2A the reported object is an **outer envelope for decisions**, conservative in the right
direction: a rule that abstains unless the whole envelope clears the margin is unaffected by whether
interior values are attained.

**Marginal subtraction.** With the same target and the same support, the marginal-subtraction
envelope is **identical** to the paired envelope in general — both depend only on the per-cell mean
differences. Pairing changes the **variance** of the estimate, not the envelope. It is kept as an
algebraic control: a discrepancy means a target/support mismatch or a bug, not a method effect.

---

## 10. Page budget

Phase-2A results **replace the focus of §5.1** (currently 4 204 characters plus
`tables/tab_simulation_comparison.tex`); the complete-support $\rho$ sweep shrinks to a sanity check
with the full grid retained as an artifact. New material takes **at most** the current §5.1 budget
plus its one table. Adding pages and then compressing the rest of the paper again is out of bounds:
that budget was spent in Phase 1.1 (`PHASE1_1_SUMMARY.md` §5).

---

## 11. Non-goals

No foundation encoder. No new dataset, no MIL retraining, no change to the Phase-1 frozen
predictions. No equivalence claim. No probabilistic coverage statement attached to any plug-in
envelope. No assumption, anywhere in the design, that the proposed rule wins.

---

## 12. What changed (author reviews, 2026-09-13)

### v1 → v2

1. **Two targets could coincide.** Primary target is now a single fixed uniform $Q$; the site-marginal
   target is demoted to an identity check and is no longer a scientific condition (§4).
2. **No bootstrap CI for an algebraic identity.** Split into H1 (fixed $\omega$ → exact decision
   equality, a verification) and H2 (varying $\omega$ → frontier comparison, the actual experiment).
   Exact $t_\omega$ values, $t=0$ and $t=\infty$ (always-abstain) added to the family; the
   hindsight-tuned threshold is scoped to the fixed-threshold family under a declared objective and
   is no longer called an upper bound (§1).
3. **Margin error redefined.** Margin violation now covers wrong-sign *and* right-sign-insufficient
   declarations, with the two sub-rates named separately; "$\mid$ decided" is NA when nothing is
   declared, including inside the bootstrap; unconditional variants added (§5).
4. **Pairs renamed by mechanism** (`refit_pair`, `regularization_pair`), true-gap distributions
   reported, and a DGP-defined `constructed_gap_pair` added as the guaranteed-signal case (§3).
5. **Execution details closed**: RNG streams per role, solver and preprocessing, resampling scheme,
   `heterogeneous_omega` composition and weights, structural mask blocks, deterministic tie handling,
   the moment the target is fixed, and pooled weights in both layers — including the balanced-design
   trap in Layer 2 (§2, §6). Oracle degenerate case and tie convention handled explicitly, with the
   validation saved as an artifact rather than quoted in prose.
6. **Connectedness corrected** from a necessary condition to a sufficient one, with the disjoint-union
   counterexample (§9).
7. **Two constraints made precise**: marginal subtraction equals the paired envelope generically, not
   only under degenerate pairing; Layer-1 deterministic containment is distinguished from Layer-2
   probabilistic coverage instead of being banned by one over-wide sentence (§2, §9).
8. **Compute**: profiling seeds disjoint from analysis seeds and technical-only; 4 workers / 8
   CPU-hours / local CPU; stop-on-overrun instead of unilateral cuts; "run once" defined to permit
   logged resumes and bug fixes (§8).

### v2 → v2.1 (interpretation only; no change to DGP, $F$, seeds, masks, target, $\delta$ or objectives)

1. **The constructed gap was never guaranteed.** With $Q(F)=0.25$, clearing $\delta$ needs mean
   accuracy on $F$ above $0.52$, not above $0.5$; the pilot minimum $0.0205$ is feasibility
   evidence, not a guarantee for every analysis seed. The claim is now "known exactly per fit, not
   assumed to clear $\delta$", and $B$'s implementability from $(x,\text{site})$ alone is stated
   (§3).
2. **Abstaining on a large true gap is no longer called over-conservative by itself.** What is
   reported is the unresolved rate among comparisons whose oracle gap exceeds $\delta$, as a cost
   in lost decision capacity. Avoidable conservatism requires exhibiting a valid tighter bound
   under the same information and assumptions (§7).
3. **"Non-dominated" is split into four labels** — coincides / non-dominated and distinct /
   dominated / strict improvement — because a point lying on the family's frontier is also
   non-dominated. The unreachability sentence now requires the stronger labels (§5, §7).
4. **The pilot is recorded honestly**: it included scientific feasibility, and it included a peek at
   the true gaps on analysis seeds 0–19. What was seen, and the fact that nothing in the design
   changed afterwards, are written down (§8).
5. **Budget**: profiling capped at 1 CPU-hour separate from the 8 CPU-hour confirmatory cap, 9
   CPU-hours planned in total; unmeasured work is recorded as NOT MEASURED rather than estimated
   into a verified number (§8).
6. **Objective confirmed**: expected regret at $c=0.5$ is primary for selecting $t^\*$; the
   resolution-constrained selection is secondary and reports INFEASIBLE/NA when no threshold meets
   the constraint; the headline stays the resolution / margin-violation trade-off with regret
   alongside, never a single scalar (§5, §7).

### v2.1 → v2.2 (one numerical convention; no change to DGP, $F$, seeds, masks, target, $\delta$, metrics or objectives)

1. **Tie convention declared** (§1): strict inequality for every rule, with
   $\texttt{tie\_tolerance}=10^{-12}$ applied to the envelope form and the standardized form alike,
   so that the H1 identity survives floating point. Discovered in the profiling smoke run of
   2026-09-13 — 30 of 26{,}064 comparisons — and fixed before any confirmatory run; the event, the
   numbers seen and the consequence are in `pilot_history` (§8).

---

## 13. Author decisions on the record (2026-09-13)

1. **Direction approved; the run is authorised at v2.1** within the budget of §8, with no further
   design-review round so long as the DGP, $F$, the seeds, the masks, the target, $\delta$ and the
   objectives are unchanged. Any change to those produces a new config and a new hash.
2. **Profiling budget**: separate from the confirmatory budget, capped at 1 CPU-hour.
3. **Objective**: expected regret at $c=0.5$ is the primary objective for $t^\*$; the
   resolution-constrained variant is a secondary analysis under the conditions in §7.
4. **§5.1 replacement plan stands.** No encoder, no new dataset, nothing outside Phase 2A.
