# FIX_SUMMARY — Phase 1 (correctness and reproducibility)

**Scope:** fix what is wrong and make it reproducible. No new research, no new experiments,
no new datasets, no new models. Every number below comes from an artifact that already
existed in the repository, or from re-running an existing script under a protocol declared
before the run.

**Companion documents:** `FIX_TRACKER.md` (issue → location → verification → fix → test →
status, plus the unresolved list), `REVIEW_RESPONSE.md` (what was claimed vs. what the
artifacts show), `REPRODUCIBILITY.md` (how to re-run it).

> **Phase 1.1 (2026-09-13).** A closure audit of this document's own Phase-1 output fixed
> nine further items (P11–P19): the pooled-vs-fold estimand mismatch, a false converse in the
> non-identification statement, an over-strong sharpness characterisation, the $\omega$-vs-$2\omega$
> width, the attribution of the $\rho=0$ near-tie, the mass-partition sentence corrected below,
> loose use of "certify", inconsistent scope statements, and the page overflow those fixes
> caused. Inline corrections are marked **"Phase 1.1 correction"** where they apply; the ledger
> is `PHASE1_1_TRACKER.md` and the before/after report is `PHASE1_1_SUMMARY.md`. Full proofs
> now live in `PROOFS.md`. Suite is **150 passed**, superseding the 142 quoted in §3.

---

## 1. The headline corrections

### 1.1 Camelyon pairing was joining records from different slides

The pilot paired ResNet-50 predictions from `results/revision_v4/external_predictions.parquet`
with Phikon predictions from `results/revision_v5/w2_phikon/final_verified/external_predictions.parquet`
on `patch_id`. Those two files are not the same split (5,528 rows / 25 slides vs. 5,459 rows /
28 slides), and `patch_id` is not unique across slides. The engine's `drop_duplicates` hid
both problems: 1,207 surviving pairs, of which **427 crossed slides** and **211 crossed
labels**.

Corrected: pair `results/revision_v4_round4/external_predictions.parquet` with the Phikon
file on the composite key `(slide_id, patch_id)`. All **5,459** reference patches pair.

| | Before | After |
|---|---|---|
| Paired units | 1,207 | 5,459 |
| Cross-slide pairs | 427 | 0 (engine raises) |
| Cross-label pairs | 211 | 0 (engine raises) |
| Uniform-target gap | $+0.211961$ | $+0.053373$ |

`compute_paired_differences` now takes a composite key, raises on a non-unique key, raises
when `label`/`cell` disagree between the two models on a paired unit, and raises on
unmatched records instead of dropping them. It records `join_key`, `n_paired`,
`n_unmatched_A`, `n_unmatched_B` in `.attrs`.

The corrected result changes the story from "Phikon wins by a wide margin" to an
**abstention**: $+0.053373$ is smaller than the target mass of a single absent centre--label
cell ($\omega=0.10$), so across all 427 masks the rule returns `UNRESOLVED` with 100%
coverage and 0% false superiority, while pooled and standardized ranking resolve 72–80% and
79–90% of masks and contradict the reference truth on up to 11.9% and 21.0%. Standardization
is the *worse* of the two, because renormalizing over surviving cells reweights whichever
centres remain.

### 1.2 The "OOF site-lookup baseline" was an oracle

All **68/68** lung TSS codes are label-pure. A TSS→majority-label lookup fitted on the whole
registry therefore scores **1.000**, not 0.883 — it was being scored on the labels it had
been fitted to. The dominance graph was comparing out-of-fold models against an oracle.

Corrected: the graph entrant `TSS-Only (OOF)` is refit inside each fold on that fold's
`split == "train"` patients only, with unseen codes falling back to the training-majority
label. It reproduces **0.882664**, matching `build_tables.py`. The registry-wide lookup is
kept under the separate name `tss_lookup_oracle_diagnostic`, reported as a diagnostic of how
much label information a site code carries, and **excluded from the dominance graph**.

A subtlety worth recording: the first attempt at an OOF lookup used the `fold` column of
`hier_patient_oof.csv` and computed a leave-fold-out lookup. That gave 0.9958, because the
complement of a test fold is *not* the training set — the real split holds out a validation
portion, so nearly every test TSS reappeared in the complement. The fix was to read the
actual splits via `audit_metadata.load_task`, the same path `build_tables.py` uses.

### 1.3 The theory claimed more than it proves

Four separate overclaims in `theory_revised.tex`, all now corrected:

- A sample cell mean $\bar D_c$ was being treated as the population conditional expectation
  $\delta_c$. The two are now defined separately, the theorem is stated at the population
  level, and the engine's output is labelled a plug-in quantity.
- An interval arising purely from missing support was described in language borrowed from
  confidence intervals. It now says explicitly that it carries **no coverage probability**,
  and that substituting $\bar\Delta_{\mathcal O}$ adds sampling error the interval does not
  represent — a wide interval is not thereby a 95% one.
- $[-\omega,+\omega]$ was called sharp for every fixed pair. If $A\equiv B$ on every input
  then $\Delta_Q=0$ for all completions and the identified region is $\{0\}$, so the claim is
  false. Theorem 2 is now an **outer** envelope, sharp exactly when the missing-cell
  contrasts are jointly unrestricted over $\mathcal C(P)$; the counterexample is stated in
  the text. Corollary 1 gains the matching variation-independence condition.
- Pairing was said to reduce variance. It does so only when $\mathrm{Cov}_c(A,B)>0$, which
  is now stated as an empirical condition rather than a theorem.

A new Corollary (`prop:site-only`) defines a label that the manuscript had been referencing
without ever declaring: a predictor depending on $x$ only through the declared domain has an
**exact** target accuracy with zero width — $1/K$ under a label-uniform target, whatever the
rule is. Its premise is substantive, and the manuscript now says so: the rule must be fixed
in advance, which is precisely what §1.2 above was violating.

### 1.4 The simulation demonstrated standardization, not support-awareness

Two protocol mismatches: the code ran `margin=0.0` while the paper declared $\delta=0.01$,
and built an oracle of $8\times500=4{,}000$ observations while the paper said 16,000.
Constants are now declared at the top of `run_extended_experiments.py`
(`N_SITES=8`, `N_PER_SITE=100`, `ORACLE_PER_SITE=2000`, `MARGIN=0.01`), fixed before the
re-run, and **not tuned to the outcome**. `fsd()` (sign contradiction; abstention is never
scored as a false declaration) and `regret()` (explicit coin-flip deferral convention, with
abstention rates reported separately) are defined in code rather than implied.

Corrected results under the declared protocol:

| $\rho$ | Tied | Pooled FSR | Std. FSR | SA FSR | Pooled regret | SA regret |
|---|---|---|---|---|---|---|
| 0.0 | 100% | 4% | 4% | 4% | 0.0012 | 0.0012 |
| 0.2 | 48% | 34% | 2% | 2% | 0.0073 | 0.0031 |
| 0.4 | 0% | 100% | 0% | 0% | 0.0362 | 0.0006 |
| 0.6 | 0% | 100% | 0% | 0% | 0.0852 | 0.0000 |
| 0.8 | 0% | 100% | 0% | 0% | 0.1590 | 0.0000 |
| 0.9 | 0% | 100% | 0% | 0% | 0.2085 | 0.0000 |

The important finding is the one the paper had not noticed: **this design has $\omega\approx0$**
(only 2 of 50 trials at $\rho=0.9$ have any missing mass), so the support-aware envelope
collapses to the standardized point estimate and the two rules make identical decisions in
100% of trials. The gain over pooled ranking belongs to **standardization to a declared
target**, not to support-awareness. The manuscript now says this in the contributions, §5.1,
the abstract and the conclusion, and `test_simulation_protocol_and_coarsening_are_as_declared`
pins it. Support-awareness is exercised only by the registry audits, where $\omega>0$.

At $\rho=0$ every trial is effectively tied, so the 4% FSR shared by all three rules is the
sign of a near-zero contrast falling inside Monte Carlo noise — the oracle's standard error
is $\approx0.005$ — not a method failure. The oracle is reported as a **finite Monte Carlo
sample**, not exact population truth.

Also: `tab_simulation_comparison.tex` previously had **no generator at all**. It now has one.

### 1.5 The coarsening experiment was not reproducible

`run_extended_experiments.py` coarsened domains with `f"grp_{hash(s) % 14}"`. Python salts
string `hash()` per process unless `PYTHONHASHSEED` is pinned, so the 14 groups differed
between runs and corresponded to nothing. The reported "width → 0.000, spurious win" was
not reproducible.

Corrected to the documented GDC Source Site map from
`results/revision_v3/source_mapping.csv`: **41** lung source sites, registry
$\omega=0.170732$ (matching `results/revision_v3/domain_resolution_audit.csv`), verdict
still **UNRESOLVED** at $\delta=0.01$.

> **Phase 1.1 correction.** The pairwise widths quoted here in Phase 1 ($1.000 \to 0.341$)
> were computed under the *pooled* single-collection estimand while the neighbouring
> single-model rows used the fold-aggregated one. Under the single fold-aggregated estimand
> now used throughout (`run_extended_experiments.run_coarsening_experiment`), the width goes
> $1.256 \to 0.766$ and the verdict is still **UNRESOLVED**. The pooled numbers remain in
> `results/extended_experiments_results.json` under `domain_coarsening.pooled_reference`.

The related audit contradiction (0.103/0.376 vs 0.397/0.291) was a misreading of the audit
columns, not a data error: 0.103/0.376 is the *residual* missing mass after pushing the
original D0 target through the map, and 0.397/0.291 is the mass *newly supported* by
coarsening.

> **Phase 1.1 correction.** Phase 1 wrote that these "do not sum to the original $\omega$".
> That was wrong, and the artifact says so. Under the single pushforward convention of
> `results/revision_v3/domain_resolution_audit.csv` they sum **exactly**:
>
> ```
> lung  : 0.102941 + 0.397059 = 0.500000  (original omega 0.500000)
> kidney: 0.375758 + 0.290909 = 0.666667  (original omega 0.666667)
> ```
>
> The two numbers partition the original missing mass into the part coarsening repairs and
> the part it does not; the substantive point survives unchanged (a D1 centre formed by
> merging label-pure raw codes can still lack a label none of its constituents ever had),
> but it must be stated as a *partition*, not as a failure to add up. §6.1 now states the
> identity explicitly. Regression: `test_revision_v6_audits.py::test_resolution_audit_residual_plus_newly_supported_equals_original_omega`.

---

## 2. Claims retracted or reworded

| Retracted | Replaced with |
|---|---|
| "eliminates false superiority (0.0%)" | The measured per-$\rho$ FSR table, including the 4% at $\rho=0$, which is a near-tie artefact. Phase 1.1: it must not be attributed to oracle Monte Carlo noise alone — the oracle contrast is a finite approximation (SE 0.0048 at $\rho=0$, same order as the $-0.0028$ contrast) *and* each rule carries evaluation sampling error; since both models are scored on the same oracle units, any variance statement about their contrast has to account for the pairing |
| "22,402 patches" as the evaluation size | The 5,459-patch reference split (28 slides); 22,402 is the full split |
| "decisively resolves foundation model superiority (100% resolution)" | 100% *abstention* with 100% coverage; the gap is real but not certifiable |
| "+0.212 Camelyon gap" | $+0.053$, consistent with the paper's own `tab_v5_encoders.tex` |
| "equivalence-margin decision rule" | **superiority** margin — no equivalence decision is made anywhere |
| "sharp" pairwise envelope | outer envelope, sharp under a stated **necessary-and-sufficient** condition (Phase 1.1: the Phase-1 "exactly when the achievable set is all of $[-1,1]^m$" was a *sufficient* condition mislabelled as a characterisation) |
| pairwise envelope "of width $\omega$" | width $2\omega$ — each model can move by $\omega$ off support and they can move in opposite directions (Phase 1.1) |
| pooled-record pairwise bounds beside fold-specific single-model bounds | one fold-aggregated estimand $\Delta=\sum_k\pi_k\Delta_{Q,k}(A_k,B_k)$ throughout (Phase 1.1) |
| Registry-wide TSS lookup as a baseline | Out-of-fold lookup as a baseline; registry-wide lookup as a named oracle diagnostic |
| `hash()`-based coarsening result | Documented GDC institution map |

---

## 3. What is now tested

`test_pairwise_bounds.py` gained 12 Phase-1 guards and `test_paper_pdf_compliance.py` is new.
Full suite: **142 passed** at the end of Phase 1; **150 passed** after Phase 1.1 added eight
more guards (fold-aggregated estimand, $2\omega$ width, diagonal achievable set — listed in
`FIX_TRACKER.md`).

The guards cover the categories the audit asked for: duplicate/non-unique IDs; mismatched
metadata between models; unmatched records; valid target weights; counting over the target
universe rather than the observed one; the exact site-only value; fold aggregation; outer
bound vs. sharp region; headline numbers regenerated from the corrected artifacts; the
declared simulation protocol and coarsening source; and a page-limit check that asserts the
last content page index rather than looking for the word "Conclusion".

> **Caveat, retained deliberately.** These tests constrain the bounds engine's contracts, the
> declared protocols, and the manuscript's numbers *relative to the stored artifacts*. They
> do **not** certify the training and inference code that produced those artifacts. A green
> suite is not evidence that the empirical pipeline upstream is correct.

---

## 4. Manuscript state

- 15 pages total. Main content — including the whole of §9 Conclusion and the Disclosure of
  Interests — ends on **page 12**; `References` begins page 13. SoICT allows 12 pages
  excluding references.
- No undefined (`??`) references. `prop:site-only` is now defined;
  `\ref{sec:limitations}` retargeted to the existing `sec:reporting` label.
- To meet the limit, two floats were demoted to cited artifacts rather than deleted: Table 4
  (`tab_inference`, the seen/unseen cluster-bootstrap intervals whose null calibration failed
  nominal) and the AUWBC per-condition tabular (`tab_v5_audit`). Both are still generated.
  The overview figure and the per-fold audit table remain in `\iffalse` blocks.
- Abstract, contributions, §5.1, §6.1, §7.1, §8 and §9 rewritten to the surviving evidence.

---

## 5. Left unresolved (with reasons)

See the table at the end of `FIX_TRACKER.md`. In short: UNI2-h checkpoint provenance cannot
be hash-verified because the weights are absent locally (U1); Camelyon16 patient grouping is
unassessed because the release exposes no patient identifier (U2); within-cell sampling error
for the five-fold OOF envelope is uncharacterized because the Clopper–Pearson module's
one-predictor-per-cell assumption fails when a TSS straddles folds (U3); the seen/unseen
bootstrap intervals failed null calibration and are exploratory only (U4); no
complete-support design can separate support-awareness from standardization, by construction
(U5); and the empirical pipeline upstream of the prediction artifacts is not certified by
these tests (U6).

U1 and U2 are reported as **unassessed, not absent**. Nothing that could not be verified has
been written up as though it did not exist.
