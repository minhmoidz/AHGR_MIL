# SOICT 2026 CABV revision — Implementation Report

**For the current state of the submission, read `revision_v3/CURRENT_STATUS.md` first** — it is
short and states only where things stand now (round 5). Everything below this line, including
the "ROUND 4" section, is historical detail kept for audit purposes.

Session dates: 2026-09-05 to 2026-09-06, five review-and-fix rounds. **Read this ROUND 4 section
next** — it is the final state of this engagement and supersedes specific claims in the Round
1-3 sections below (kept intact further down as the historical record). Round 1: W0 (full), W1
(core), W2 (core), E5.3. Round 2: fixed three places where a Round-1 "FIXED" claim was not
actually fixed end-to-end, plus W3 (CLI) and W4 (inference) built from scratch. Round 3: fixed a
silent bootstrap-denominator bug, an un-validated significance claim (via a real null-simulation
calibration check), a CLI circularity bug, a metadata certificate ignoring its own `--target`, a
stale Table 4, and E5.1/E5.2 methodology issues. **Round 4 (this section): a further review found
three MORE concrete bugs in the round-3 "FIXED" `check_registry_prediction_consistency`** (a
crash on any multi-slide registry, a silently-accepted swapped-domain pair, and CSV loaders that
silently coerced zero-padded codes like "05" to the integer 5), required a full manuscript and
claim-evidence-matrix rewrite consistent with every artifact produced so far, required W7
(reproducibility runner, pinned fetches), and required trimming the manuscript toward the
12-page budget. All of this is done in this round; the honest result on the page count is
**not fully compliant (15 body pages, 3 over budget)** after real, substantial, content-preserving
cuts — stated plainly in Sect. "Submission status" below, not rounded away.

## ROUND 4 — what a further review found wrong in "FIXED" round-3 code, and the fix

### 4-1. `check_registry_prediction_consistency` crashed on any real (multi-slide) registry

**Reviewer check:** called the function with a registry containing a genuine multi-slide patient
(two rows, same `patient_id`, e.g. two WSIs from one case) — exactly the normal case for this
project's own registries (31 lung patients have 2+ slides) — and it raised
`ValueError: Length mismatch: Expected 2 rows, received array of length 3`.

**Root cause, reproduced before fixing:** the code built a per-patient label lookup as
`registry.drop_duplicates("patient_id").set_index(registry.patient_id.astype(str))` — assigning
the FULL-length (non-deduplicated) `patient_id` column as the index of the shorter, already-
deduplicated frame. Confirmed with a 3-row/2-patient synthetic registry: raises immediately.

**Fix:** the deduplicated frame's index is now built from its OWN `patient_id` column
(`patient_table.index = patient_table["patient_id"]`, after `patient_table =
registry.drop_duplicates("patient_id")`), and a NEW check runs before dedup: every row sharing a
`patient_id` must agree on label and domain, raising a clear error otherwise (a real registry
data-integrity problem `drop_duplicates` would previously have silently papered over by keeping
whichever row came first). Verified: the exact multi-slide registry that crashed now returns a
clean diagnostics dict.

### 4-2. Swapped domains between two patients passed silently

**Reviewer check:** two patients whose domains are swapped between the registry and the
predictions file (patient A's registry domain assigned to patient B's prediction row and vice
versa) — each domain individually still a valid registry domain, so nothing looks wrong in
aggregate.

**Root cause, reproduced before fixing:** the domain check only computed
`set(predictions.domain) - set(registry.tss)` — a vocabulary-level overlap check. Two swapped
domains, each already present in the registry's overall vocabulary, produce an empty difference
and the function returned successfully.

**Fix:** predictions are now merged to a per-patient table (built the same way as 4-1's fix) and
each patient's OWN domain is compared against their OWN registry record; a mismatch anywhere
raises with the offending patient IDs and both domain values shown. Verified: the exact swapped-
domain registry/predictions pair from the reviewer's report is now rejected.

### 4-3. CSV loaders silently turned "05" into the integer 5

**Reviewer check:** the CLI's `load_registry`/`load_target`/`load_predictions`/
`load_site_only_lookup` all called bare `pd.read_csv(path)` with no `dtype` argument. A TSS-style
code column containing values like `"05"`, `"18"` gets inferred as `int64` by pandas by default,
silently dropping the leading zero — precisely the R04 discipline ("TSS is a string, never
coerced to numeric") this project otherwise insists on, violated in the one place (the generic
CLI) meant to be reusable outside this project's own pre-cleaned data.

**Fix:** a shared `_read_csv_preserving_id_strings` helper forces `dtype=str` on every column
that could plausibly be an ID or domain code (`patient_id`, `domain_id`, `slide_id`, plus the
registry's user-specified site/patient/sample column names) before any other processing;
verified with a `"05"`/`"18"` registry and a `"05"` domain in a predictions file — both preserved
exactly.

**Tests added for all three (all pass):**
`test_registry_prediction_join_accepts_multislide_patient_registry`,
`test_registry_prediction_join_rejects_internally_inconsistent_multislide_registry`,
`test_registry_prediction_join_rejects_swapped_domains_same_vocabulary`,
`test_load_registry_preserves_zero_padded_tss_codes`,
`test_load_predictions_preserves_zero_padded_domain_codes`. Full suite: **86/86 pass**
(`python3 -m pytest soict_siteconfound/ -q`).

### 4-4. Uncertainty reporting was still overselling zero-exclusion

**Reviewer requirement:** don't just drop the p-value and keep emphasizing intervals that exclude
zero; report the interval's OWN empirical coverage shortfall, not only the tail-fraction's
Type-I inflation; call the null what it actually is (a marginal associational null of one specific
synthetic generator, not "zero causal effect"); draw no significance/ranking conclusion from
zero-exclusion anywhere.

**Fix:** `inference_engine.py`'s docstrings and `w4_inference_recompute.py`'s verdict text now
state BOTH diagnostics from the null-simulation check side by side: empirical Type-I rate `0.066`
vs. nominal `0.05` (`+32%`), AND the interval's own coverage of the true null value, `0.933` vs.
nominal `0.95` (a `0.0175` shortfall) — a reviewer-requested addition; the round-3 text had
computed but not surfaced this second number. All resulting intervals are now called
"**exploratory percentile-bootstrap intervals**," never "approximate confidence intervals," and
the null is described as "the generator's own marginal associational null for `group`" with an
explicit disclaimer that this is a statement about one synthetic logistic model, not a causal
claim about the real seen/unseen effect. `paper.tex` §7.3 and Table 4's caption were rewritten to
match; no sentence anywhere states or implies a ranking/significance conclusion from an interval
excluding zero.

### 4-5. Monte Carlo SE in E5.1 (already flagged round 3, re-verified and closed here)

Confirmed already fixed in the round-3 pass (`e51_recompute_monte_carlo_se.py`, seed-first
aggregation, measured 0.62 mean pairwise correlation across grid cells at a shared seed) and
folded into the main manuscript narrative this round (paper.tex §5, "Standardization is
actionable...").

### 4-6. Full manuscript rewrite and claim-evidence-matrix rewrite

**paper.tex**: abstract, contributions, theory section framing, all four table captions, the
registry-audit section (new domain-resolution subsection, §6.1's "Raw codes are not
institutions"), the known-truth section (new E5.1 subsection), the Patho-Bench section (real
4-state breakdown replacing "0/95"), the case-study section (registry-omega-vs-OOF-envelope-width
distinction made explicit), the inference section (exploratory-interval language throughout,
Brier/NLL proper-scoring-rule correction, small-site-effect reframed as descriptive-only), and
the conclusion were all rewritten this round to be consistent with every artifact produced across
all four rounds. Self-referential "an earlier draft/pass of this analysis" language and the WISP
mitigation's detailed paragraph were removed from the paper text (available in
`results/site_subspace/summary.json` and this report only).

**claim_evidence_matrix.md**: rewritten with 9 new/updated theorem rows (B10-B11), 4 new
known-truth rows (C13-C16), 5 new/updated registry-audit rows (D3-patient, D9-D13 domain
resolution), 1 updated Patho-Bench row (D8, now the real 4-state count), 1 new case-study row
(E20, omega-vs-envelope-width), 3 new withheld-claims rows (F8-F10: unverified Patho-Bench
candidates, uncalibrated bootstrap, the generator-null-is-not-causal disclaimer), 2 new/updated
pre-empted-objection rows (G3, G6 rewritten; G8-G9 new), and a new section H (4 rows) for the W7
reproducibility artifacts. Existing rows that did not change (most of Sections A, B1-B9, most of
C, most of D, E1-E3/E6/E8-E10/E13-E15/E18-E19, all of F1-F7) were left as they were verified to
still hold, not rewritten for the sake of it.

### 4-7. W7: pinned fetches, staged runner, end-to-end CLI test

`fetch_pathobench_readiness.sh` and `fetch_pathorob_metadata.sh` previously did
`git clone --depth 1` from whichever commit `main` currently pointed to, with NO commit pinning
anywhere despite the paper citing specific commits — confirmed by reading the scripts directly
(R22). Fixed: both now pin the exact full commit hash from `references.bib`
(`60fde3a9138b2fb27a163ed6f3e2cf0ef7e8f387` for Patho-Bench,
`6583cf0b0d902c8cc032308262fa3a3befdc0687` for PathoROB), `git checkout` it explicitly, and verify
`git rev-parse HEAD` matches afterward, exiting 1 on mismatch. `fetch_danta_splits.sh` is new
(DANTA had no fetch script at all before); its URL and commit
(`d3cf44df27937e6581c574337142f3e8e40a82f9`, `https://github.com/Kinajus/DANTA-MIL`) were copied
verbatim from `references.bib`'s `dantarepo` entry, not invented. All three commits were verified
to actually exist on their respective remotes this session via lightweight `git ls-remote` /
Hugging Face commits-API calls (no full clone needed for this check) — all three came back as the
current `main` HEAD of their repos.

`run_pipeline_v3.sh` replaces the flat, all-stages-unconditionally `run_pipeline.sh` with named
stages (`metadata | bounds | inference | tables | cli_e2e | all`) and a `--mode smoke|full`
switch; `README.md` updated to document both entrypoints, with `run_pipeline.sh` explicitly kept
as the pre-revision baseline for diffing, not a current-results claim. **Actually executed this
session**: `run_pipeline_v3.sh --mode smoke --stage all` (exit 0, <1 minute) including a real
`cli_e2e` stage that builds a tiny synthetic registry+predictions pair, invokes
`python -m soict_siteconfound.cabv_cli` as a subprocess exactly as a user would, and asserts the
resulting JSON has the expected top-level shape.

## ROUND 4 — engine / integration / manuscript sync (updated from Round 3's table)

| Item | Engine | Integration | Manuscript |
|---|---|---|---|
| 1. `check_registry_prediction_consistency` bugs | **FIXED** — 3 concrete bugs found and fixed, each with a reproducing test | **FIXED** — full suite 86/86 | n/a (CLI-only) |
| 2. Uncertainty language (marginal-null, exploratory, coverage shortfall) | **FIXED** | **FIXED** in `w4_inference_recompute.py` verdict text | **FIXED** — paper.tex §7.3 and Table 4 caption rewritten |
| 3. E5.1 Monte Carlo SE (seed-first) | **FIXED** (round 3, re-verified) | **FIXED** | **FIXED** — folded into paper.tex §5 this round |
| 4. Full manuscript + claim-evidence-matrix rewrite | n/a | n/a | **DONE** — see 4-6 above; page-budget trim below is honestly incomplete |
| 5. W7 (pinned fetches, staged runner, CLI e2e) | **FIXED** | **FIXED**, smoke mode actually run | n/a |
| 6. Trim to 12 pages | n/a | n/a | **NOT FULLY DONE** — 15 body pages, down from 16 at the start of this round; see "Submission status" |
| 7. Tests/smoke/compile/PDF-text check | **DONE** — 86/86 pytest, PDF text-searched (not just grep on .tex), 0 stale numbers found, 0 `??` unresolved refs | | |
| 8. Deliverables (pdf/tex, matrix, commands, tracker, report) | **DONE**, itemized below | | |

## ROUND 4 — Submission status (honest)

- **Body: 15 pages** (pages 1-15 of the compiled 17-page PDF; references pages 16-17). This is
  **3 pages over the 12-page budget**, down from 16 pages at the start of this round (a genuine,
  content-preserving reduction achieved by condensing Related Work, the DANTA/PathoROB
  subsections, the site-probe subsection, all four table captions, the stress-test subsection,
  and the Introduction/Discussion prose, plus removing the WISP paragraph and self-referential
  "earlier draft/pass" language) while simultaneously ADDING the domain-resolution and E5.1
  findings the plan requires be in the main narrative. Further cuts were not made because the
  remaining content is either explicitly protected (theorem conditions in Sect. 3, the CABV
  contract in Sect. 4, the inference-limitation language in Sect. 8) or itself new, required
  content (the domain-resolution and E5.1 subsections). If further trimming is wanted, the
  highest-value remaining targets, in order, are: (a) cutting Sect. 4.2/6.2's remaining prose
  further, (b) moving the stress-test subsection (Sect. 4.2) to a one-line pointer with the
  detail in this report only, (c) reducing Table 2 from 7 rows to the 4 most load-bearing ones
  with the rest in an artifact. None of these were done because each would remove content this
  round's own instructions asked to keep (empirical robustness validation) or because time ran
  out on this pass.
- **PDF verified by full-text search** (not just grepping `.tex` source), per instruction: `0.436`,
  `94.3%`, `94%`, `Holm-corrected`, `earlier draft`, `earlier pass`, `nuisance subspace` all absent
  from the compiled PDF's extracted text; `??` (unresolved LaTeX references) count is 0.
- Author block: still placeholder. Genuinely blocked on the user; flagged once, not repeated,
  page budget for it is unaffected by anything in this round (title/author block occupies the top
  of page 1 regardless of body length elsewhere).
- Full test suite: **86/86 pass**.

## ROUND 4b — a self-inflicted data-loss incident, disclosed in full

While updating `issue_tracker.csv`'s R22 row via a Python read-modify-write script, the script
opened the CSV in write mode, then raised `ValueError: dict contains fields not in fieldnames`
inside `csv.DictWriter.writerows` before any rows were written — but the `open(path, "w")` call
had already truncated the file to empty on open, and `writeheader()` had already run. Net effect:
**all 23 rows of `issue_tracker.csv` (the detailed R01-R23 engine/integration/manuscript-level
history built up across all four rounds) were destroyed**, leaving only the header row. The file
was untracked by git (`?? soict_siteconfound/revision_v3/issue_tracker.csv`), so git history could
not recover it, and no filesystem-level backup existed.

**Recovery:** the file was reconstructed from three still-intact sources: (1) the R01-R23 issue
*definitions* (severity + original problem statement) in `SOICT2026_MASTER_IMPLEMENTATION_PLAN.md`
lines 60-82, which is where the R-numbering originates; (2) this report's own Round 1-4 sections
above, which independently narrate the fix for nearly every issue in detail; (3)
`revision_v3/STATUS.md`'s round-by-round summaries. Every reconstructed row's `status` and
`engine_level`/`integration_level`/`manuscript_level` content is sourced from one of these three
documents, not invented; rows where the original tracker's exact prior wording could not be
recovered verbatim (e.g., R09/R10/R19's precise original evidence citations) are marked with a
narrower, more conservative status note rather than a confident restatement, and R12/R13 (never
reached in any round, so nothing to reconstruct) are left honestly `OPEN`. The reconstructed file
was verified via a Python round-trip (write, then re-read with `csv.DictReader`, confirm 23 rows
with the expected `id` values) before being treated as final.

**Process fix applied going forward this session:** no further read-modify-write CSV edit opens
the target file in `"w"` mode before the new row data is fully constructed and validated in
memory; the write step is now the last, single, already-verified statement in each such script.

## ROUND 4 — Outstanding after this round

1. **Page trim** to reach 12 pages is not complete (see above) — needs either explicit user
   sign-off to cut further into the empirical-validation sections, or acceptance of a longer body.
2. **Author names/affiliations/funding**: still blocked on the user.
3. The three pinned fetch scripts' actual `git clone` step was not executed end-to-end this pass
   (only verified the pinned commits are real, reachable, and match the paper's citations via
   lightweight `ls-remote`/API calls) — recommend one live run of each script before submission.
4. Everything listed as OPEN in `issue_tracker.csv` after round 3 (R11's CPTAC-site-coding
   verification, R12-R14, R16-R18, R21's author block) remains open; nothing in this round closed
   an issue that was not explicitly targeted by the reviewer's 7 items.

## Historical record: Round 1 / Round 2 / Round 3 report (unchanged below, superseded where noted above)
un-validated significance claim, a CLI circularity bug in SITE_ONLY, a metadata certificate that
ignored its own `--target` argument, an unfixed stale table (Table 4), and methodological issues
in the E5.1 pilot — all addressed below, each with a genuine counterexample test, not just a
reproduction of an existing number.

## ROUND 3 — engine / integration / manuscript sync status (answering the reviewer's explicit question)

| Item | Engine | Integration | Manuscript |
|---|---|---|---|
| 1. Bootstrap missing-strata diagnostics | **FIXED** — vectorized, full stratum-presence histogram, full-strata-only CI/p | **FIXED** — w4_inference_recompute.py reports counts explicitly | Not separately quoted in prose (methodology described; exact count only in INFERENCE_SPEC.md) |
| 2. Null-simulation calibration / Holm | **FIXED** — null_simulation_calibration implemented and run (4000 datasets) | **FIXED** — recompute script runs calibration BEFORE trusting any real p-value; Holm suppressed (null) when uncalibrated | **FIXED** — Table 4 + prose rewritten: no p-value/Holm anywhere, calibration finding (0.066 vs nominal 0.05) stated explicitly |
| 3. SITE_ONLY circularity in CLI | **FIXED** — bounds_engine's consistency check now actually receives real data | **FIXED** — new `--site-only-lookup` frozen-spec argument; old evaluation-label-fitting path removed | n/a (CLI-only) |
| 4. Metadata certificate applying declared Q | **FIXED** — `certify()` takes an optional `target` and determines status against it via `bounds_engine.unsupported_mass` | **FIXED** — CLI computes target before calling `certify()`; registry-prediction join/label/domain-scheme validated | n/a (CLI-only) |
| 5. table_inference wired to new artifacts | **FIXED** — inference_engine covers accuracy AND Brier/NLL/Confidence (secondary family) | **FIXED** — build_tables.py's table_inference reads the new CSVs, old JSON path removed | **FIXED** — Table 4 caption/columns/prose rewritten; no stale interval remains (grep-verified) |
| 6. E5.1 pilot methodology | **FIXED** — point/envelope/midpoint structurally separated; "coverage"->"containment" renamed; correct-unit Monte Carlo SE | **FIXED** — final 50-seed run under a frozen config, superseding the pilot | Not yet in manuscript (stated as open) |
| 7. E5.2 network access | **FIXED** — real HTTPS fetch works (curl itself was broken, not a policy block); all 95 tasks' actual files fetched and value-checked | **FIXED** — e52_pathobench_audit.py runs end-to-end | Not yet in manuscript (stated as open) |
| 8. claim-evidence matrix / trim / repro runner | Not reached | Not reached | Not reached (see Outstanding) |

**Nothing here is claimed "PASS" as a permanent state.** Rounds 1->2->3 each found real defects
in the *previous* round's "FIXED" claims by checking artifacts directly rather than trusting a
summary. The discipline that caught these (open the actual file/rerun the actual number) should
be applied once more before submission.

## ROUND 3 — issue-by-issue detail (new counterexample tests only, not just reproductions)

### 3-1. Bootstrap missing-strata bug (R07)

**Reviewer check:** counted 491/10000 draws (seed 20260905) missing at least one of the 10
declared (fold,label) strata on the shipped artifact, while the reported diagnostic said 0.

**Root cause:** `domain_cluster_bootstrap` silently averaged over WHICHEVER strata were present
in a given resample; the `n_missing_strata` counter only ever flagged the rare all-strata-missing
case. So ~4.9% of draws quietly averaged over 6-9 strata instead of the declared 10 -- a silent
denominator change the estimand-consistency requirement forbids.

**Fix:** rewrote the bootstrap to be fully vectorized (`rng.multinomial` + matrix multiply --
10,000 reps in ~1s instead of ~5 minutes, which is what makes Section 3-2's calibration check
computationally possible at all) and to report a full stratum-presence histogram; the CI/p now
come ONLY from full-declared-stratum draws, with the excluded fraction reported, not hidden.
Verified: at seed 20260905 the vectorized implementation gives 493/10000 (not bit-identical to
491 because `rng.multinomial` consumes the seeded generator differently from a sequential
`rng.choice` loop -- both are correct, distributionally-equivalent samplers; this is documented
RNG-implementation sensitivity, not a bug, and the test asserts a tolerance band, not exact
equality). **New counterexample test**
(`test_domain_cluster_bootstrap_missing_stratum_counterexample_is_constructible_directly`):
a small, hand-built dataset where domain A is the ONLY source of one stratum's minority group, so
resamples that happen to drop domain A entirely provably invalidate that stratum -- verified this
happens a nonzero, predictable fraction of the time.

### 3-2. Null-simulation calibration (R06)

**Requirement:** do not call the bootstrap tail fraction a pivotal/validated test without a null
check; if invalid, report CI only and drop the significance claim; declare hypothesis families
before computing p-values, and do not choose a family after seeing results.

**What was done:** `inference_engine.null_simulation_calibration` simulates outcomes under a
KNOWN true null (zero causal effect of seen/unseen status) but with realistic domain-level
dependence (a shared random effect per TSS domain, reusing the REAL fold/domain/label/group
structure of the actual HIER predictions -- not a synthetic structure invented to be convenient).
First pass: 1000 null datasets gave empirical Type-I rate 0.074 (SE 0.0083) -- barely within a
3-SE band, too imprecise to trust. **Declared BEFORE re-running** (not after seeing an unwanted
number) that precision would be increased to 4000 datasets if the first pass was inconclusive;
the 4000-dataset run gives **0.0663 (SE 0.0039), +32% relative to nominal 0.05, outside the 3-SE
band** -- a real, non-noise finding of mild anti-conservatism. Consequence, applied automatically
by the pipeline: `calibrated=False`, so **no p-value, no Holm-adjusted p-value is computed or
reported for ANY of the 3 primary-family models** (`results/revision_v3/inference_gap_recompute.csv`
has `holm_adjusted_p_within_declared_primary_family=null` throughout). The declared primary
family (accuracy for MIL-A, MIL-B, mean-logistic — 3 tests, named in `DECLARED_PRIMARY_FAMILY`
BEFORE any p-value was computed) and the fact that it was never altered after seeing results is
recorded in the script itself, not asserted after the fact. Brier/NLL/Confidence (secondary
family) were never calibration-checked at all (a continuous-outcome null generator was out of
this pass's time budget) and are reported as approximate CIs for that additional, explicitly
stated reason.

### 3-3. SITE_ONLY CLI circularity (R08)

**Reviewer requirement:** do not fit the lookup from evaluation labels; accept a frozen
training-time predictor specification and check consistency; add a regression test that a real
`correct=0` at a single target cell is never turned into exact accuracy=1.

**Root cause confirmed by reading the code:** `evaluate_predictions`'s SITE_ONLY branch called
`site_only_lookup(predictions[...])` — fitting `g(s)` = majority TRUE LABEL using the SAME
`--predictions` file being "evaluated," and passed an EMPTY `{}` as the observed-cell-accuracy
argument, so `bounds_engine`'s own consistency check (added in Round 1) was structurally
unreachable — it never saw real data to check against.

**Fix:** SITE_ONLY now requires a separate `--site-only-lookup domain_id,predicted_label` CSV,
loaded independently of `--predictions`; the REAL per-cell accuracy from `--predictions` is now
passed into `bounds_engine.predictor_aware_accuracy_bounds`, so the existing consistency check
actually runs. **New regression test**
(`test_cli_site_only_does_not_turn_a_wrong_prediction_into_exact_accuracy_one`): domain A has one
evaluation patient with true label 1 and observed `correct=0.0`; the frozen lookup declares
`g(A)=0`; the CLI is asserted to report the exact value `0.0` for a target concentrated on that
cell, not `1.0`. A second new test asserts the CLI REJECTS SITE_ONLY when no
`--site-only-lookup` is given, rather than silently falling back to the circular behavior.

### 3-4. Metadata certificate ignoring `--target` (R08 continued)

**Root cause confirmed by reading the code:** `cabv_cli.py` called `certify(registry, args.task)`
*before* the CLI's target was even constructed, so the metadata certificate's own positivity
status was always computed from `identifiability_certificate`'s internal hardcoded default (every
observed site x every observed label), regardless of what `--target` declared. A parallel,
separate `declared_target_registry_support` block existed, but it was a SEPARATE computation, not
the actual `metadata_certificate.status` a reader would read as "the" certificate.

**Fix:** `identifiability_certificate.certify()` now accepts an optional `target` and, when
given, determines `TARGET-POSITIVITY-VIOLATION` vs. `EMPIRICAL-SUPPORT-COMPLETE` via
`bounds_engine.unsupported_mass(target, observed_cells)` — the SAME primitive the CLI's
prediction path and `build_tables.py` use. `cabv_cli.py` now computes the target first and passes
it into `certify()`. **New counterexample tests**: one registry with full support at the
*default* resolution but a declared target that ALSO covers a domain absent from the registry
entirely — the certificate must (and now does) report `TARGET-POSITIVITY-VIOLATION`, not
`EMPIRICAL-SUPPORT-COMPLETE`; and the inverse (default reports a violation, but a narrower,
legitimately-declared target is fully covered — certificate must report `EMPIRICAL-SUPPORT-
COMPLETE`). Also added `check_registry_prediction_consistency()`, validating the registry-
prediction JOIN (unknown patients, label disagreement, total domain-ID-scheme mismatch) before
any prediction_evaluation number is trusted.

### 3-5. table_inference (Table 4) still reading the stale pipeline (R06/R05)

**Root cause:** `build_tables.py::table_inference` still read `oof_clustered_inference.json` (the
pre-revision, estimand-mismatched pipeline) even after `inference_engine.py` was built in Round
2 — the new engine existed but Table 4's actual generator was never rewired to it, exactly the
same class of gap as Round 2's R02 table bug.

**Fix:** rewrote `table_inference` to read `results/revision_v3/inference_gap_recompute.csv`
(accuracy) and `..._secondary.csv` (Brier/NLL/Confidence), both produced by
`inference_engine.domain_cluster_bootstrap`. Dropped the Perm./Holm p columns entirely (Section
3-2: not validated); regenerated `tab_inference.tex`; recompiled the PDF; grep-verified no
`Perm.` or `Holm` column content remains and no stale interval numbers survive.

### 3-6. E5.1 pilot methodology issues (R20)

Reviewer requirement: separate point estimator / envelope / midpoint heuristic structurally;
separate envelope containment from statistical coverage; compute Monte Carlo SE at the correct
replicate unit; only then run the frozen final configuration.

**Fixed and reran** (`revision_v3/E51_RESULTS.md` has full detail): `is_exact_support_complete`,
`point_estimate_when_exact`, `envelope_lower/upper/width`, and `envelope_midpoint_heuristic` are
now four separate columns; the former "coverage" column is renamed
`envelope_contains_oracle_target` with an explicit statement that this is NOT a claimed
statistical-coverage property; Monte Carlo SEs are now computed from the 50 seeds WITHIN each
fixed grid cell (the genuine i.i.d. unit) combined via the standard law-of-total-variance formula,
not pooled across the 9 distinct (non-random) grid design points. Final run:
`e51_final_config.json`, n_seeds=50, frozen before running. While investigating a nonzero
"containment" rate at `rho` values where the estimator was always exact (which the wrong general
reasoning in the pilot write-up claimed should be ~0), inspection of the raw per-replicate data
found a genuine, mechanistically-understood cause (a degenerate low-signal classifier landing
exactly on the balanced oracle's 0.500) — corrected in the write-up rather than left as an
unexplained anomaly.

### 3-7. E5.2 network access (R11)

Reviewer instruction: lack of a local Patho-Bench clone is not a scientific blocker; try the
environment's actual network/approval mechanism; if truly inaccessible, say so and fall back.

**Finding: network access works.** `curl` itself throws a library symbol-lookup error in this
environment (unrelated to any access policy), but Python's `urllib.request` reaches
`huggingface.co` successfully (HTTP 200 confirmed). Used the HF dataset API to enumerate Patho-
Bench's full file tree (607 entries, 95 tasks each with `config.yaml` + `k=all.tsv`) and
downloaded every one of the 190 files directly (~5MB total, no images, no patient-identifying raw
data — only the already-public released metadata split files). Reclassified all 95 tasks with a
REAL, full-file, value-level check (TCGA-barcode regex match rate on actual sample IDs, real
column-value non-degeneracy) instead of a column-name allowlist + 5-row preview. Result: 0
`EXPLICIT_FIELD`, 0 verified `DERIVABLE_ID`, 47 `JOINABLE_PUBLIC_METADATA_CANDIDATE_UNVERIFIED`
(mostly CPTAC case IDs like `01CO015`, confirmed by hand NOT to be TCGA barcodes, plus PANDA and
BRACS, both checked and found to carry no provenance signal in the released file itself), 48
`UNRESOLVED_WITHIN_AUDIT_SCOPE`. **This is the real number, not padded to meet the plan's
numeric target** of 3-5 verified external registries — none were verified this pass; see
`revision_v3/E52_RESULTS.md` for the single highest-value next step (CPTAC's own site-coding
documentation, not located this pass).

## Historical record: Round 1 / Round 2 report (unchanged below, superseded where noted above)

## 1. Verdict: NEEDS_FIX (technical readiness only, not an accept/reject prediction)

**Critical gate (R01-R05): FIXED at the engine and manuscript level, but treat this as
provisionally verified, not permanently closed.** Pass 1 marked R01/R02/R04 FIXED; a reviewer then
found that the R02 fix had not reached the actual table-generation pipeline (the PDF still showed
the old number), that the R04 fix's own computation had a bug making it vacuously "pass," and that
the R01 theorem fix still conflated a population estimand with a sample plug-in estimator inside
its own proof. All three are now fixed and independently re-verified (Section 3). Given that
history, a third check before submission is warranted rather than assumed unnecessary.

**W3 (CLI) and W4 (inference, accuracy outcome) are now done.** W4's Brier/NLL/Confidence outcomes,
most of W5 (E5.1, E5.2, E5.4, E5.5), and the full W6 manuscript rewrite (beyond the specific
claims corrected here) remain **not done**. The plan's own schedule spans 2026-09-05 to
2026-09-16; two passes in one day is a fraction of that.

## 2. Snapshot

Unchanged from pass 1's baseline (`revision_v3/BASELINE_SNAPSHOT.md`, `pre_revision_sha256.txt`,
`environment.txt`): repo `/mnt/data/minhtt/Gmmamba_ours`, branch
`repair/r2a1-cache-contract-closeout-20260815`, HEAD `055cbd8e2fa1271a34dd437e5f88c5107b956725`;
`soict_siteconfound/` untracked by git; G0 data-integrity gate PASS (946/894 patients, zero
train/val/test overlap, OOF matches registry 1:1). No canonical data, split, checkpoint or
prediction file has been modified in either pass. New files this pass:
`soict_siteconfound/inference_engine.py`, `test_inference_engine.py`, `test_cabv_cli.py`,
`revision_v3/build_source_mapping.py`, `revision_v3/w4_inference_recompute.py`,
`revision_v3/INFERENCE_SPEC.md`, `revision_v3/ARTIFACT_CONTRACT.md`; modified:
`bounds_engine.py`, `cabv_cli.py`, `build_tables.py`, `theory.md` (v3→v4),
`manuscript/paper.tex`, `manuscript/claim_evidence_matrix.md` (2 rows patched),
`manuscript/tables/tab_consequence.tex` (regenerated), `revision_v3/w1_domain_resolution_audit.py`,
`revision_v3/w1_seen_unseen_d1_rerun.py`, `revision_v3/w2_predictor_bounds_recompute.py`,
`results/revision_v3/source_mapping.csv` (entity types corrected).

## 3. Issue closure — what a reviewer directly falsified in pass 1, and the fix

This section exists because a generic "R01-R23 status table" (Section 4 below) is not enough after
a reviewer demonstrated that FIXED did not always mean fixed. Each item here names the exact
artifact the reviewer checked, what it showed, and the independently-reproduced fix.

### 3a. R02 — `manuscript/tables/tab_consequence.tex` still had the old number

**Reviewer check:** opened the actual `.tex` file `\rawinput` by the paper, not just the round-1
report's prose. Found `TSS-only lookup & 0.883 & -- & -- & [0.436, 0.936] & 0.500 \\` — the exact
pre-revision, R02-defective interval, even though `theory.md` and a side-channel
`revision_v3/w2_predictor_bounds_recompute.py` script had already been "fixed."

**Root cause:** `build_tables.py::table_consequence` read `results/partial_identification.json`
(the old, never-deleted file) directly; the round-1 fix never touched this function.

**Fix:** `build_tables.py` now imports `bounds_engine` and computes the table from it directly —
the same module used everywhere else. Regenerated `tab_consequence.tex`:
```
MIL-A & 0.906 & 0.937 & 0.811 & [0.338, 0.965] & 0.628 \\
MIL-B & 0.897 & 0.930 & 0.798 & [0.339, 0.967] & 0.628 \\
TSS-only lookup & 0.862... -> corrected to 0.883 & -- & -- & 0.500 (exact, Prop.~2) & n/a (exact) \\
```
(The TSS-only pooled-accuracy figure itself was also wrong in my first attempt at this fix — see
3d below.) `grep -rn "0.436\|94\.3\\\\%\|94\\\\%" manuscript/` now returns only one row in
`claim_evidence_matrix.md`, explicitly labeled `SUPERSEDED` with the correction (Section 3e).

### 3b. R04 — the pushforward computation was vacuous

**Reviewer check:** re-derived, by hand/independently, what the correct domain-coarsening
pushforward omega should be for the actual lung/kidney TSS→source-name map, getting
`lung=0.10294117647058823`, `kidney=0.37575757575757573`, and pointed out the shipped
`pushforward_omega_d0_to_d1` always returned exactly `0.0` for both tasks.

**Root cause:** the function computed `d0_cells` from `patients[["tss","label"]]` — i.e. only
*observed* raw-TSS cells — then mapped those through to D1 and checked membership in the D1
registry. Since every observed D0 cell trivially maps to an already-observed D1 cell (same
patients), this was tautologically always zero, regardless of the actual mapping.

**Fix:** `bounds_engine.pushforward_target` now pushes the FULL D0 target grid (all 68×2 / 55×3
cells, including zero-count ones) through the map, and `unsupported_mass` checks the result
against the true D1-observed support. Re-ran:
```
$ python3 soict_siteconfound/revision_v3/w1_domain_resolution_audit.py
...pushforward_omega_from_D0_uniform_target...
lung   D1_source_name  ...  0.102941
kidney D1_source_name  ...  0.375758
```
Matches the reviewer's reference to full float precision. Two new counterexample tests
(`test_pushforward_does_not_always_resolve_missing_cells_counterexample`,
`test_pushforward_can_resolve_missing_cells_when_labels_complement`) prove the function can return
both a positive and a zero result depending on the actual label structure being merged, closing
the "coarsening always resolves omega=0" tautology risk for good.

### 3c. R01/R03 — the theorem's own proof still conflated population and sample

**Reviewer check:** read the actual proof text in `theory.md` (round 1) and found Proposition 1's
sufficiency proof wrote `R_Q(f) = sum_{(s,y) in O_n} Q(s,y) * hat_r_f(s,y)` — an equality between
the population estimand `R_Q(f)` and a finite-sample empirical average `hat_r_f`. Separately, the
necessity direction required the missing cell's loss to be driven to *exactly* 0 and 1
("cell-separating"), which is sufficient but not necessary for non-identification: a bounded loss
that can only vary between 0.2 and 0.8 at a missing cell already breaks identification, with a
narrower sharp interval than the full [0,1].

**Fix:** `theory.md` v4 restates Proposition 1 purely in terms of the population law `P` and
population conditional risk `r_f` (never introducing `hat_r_f` inside an identification proof);
introduces the achievable range `A_{f,l}(s,y) subseteq [0,1]` and restates necessity as "the
achievable range has more than one point" (Prop. 1'), with the 0.2/0.8 example given explicitly;
generalizes Proposition 2 to the real driving property ("loss is X-invariant at the cell", not
"0-1 loss specifically") and notes this in principle extends to Brier/NLL for a site-only
*probabilistic* predictor, though not implemented; and separates the plug-in estimator into its
own explicitly-labeled remark under Corollary 3. `paper.tex` Sect. 3 rewritten to match line for
line (Prop. `prop:support`/`prop:necessity`/`prop:site-only`, Corollary `cor:bound`).

### 3d. New unit bug found while reconciling 3a: slide vs. patient granularity

While fixing 3a, reconciling the new TSS-only pooled accuracy (0.862, read from
`results/tss_only_fivefold.csv`) against the pre-existing, untouched prose figure "0.883±0.031"
revealed that `results/tss_only_fivefold.csv` (and therefore `tab_registry.tex`, unmodified this
pass) is computed at **slide** granularity by `audit_metadata.py`'s `load_task` output (one row
per slide, not deduplicated to one row per patient) — inconsistent with this project's own stated
patient-level primary metric (`splits/canonical/TCGA-Lung/README.md` rule 3). Fixed
`table_consequence` to compute the TSS-only pooled accuracy directly at patient level
(deduplicating before the train/test split), giving `0.8826638...` ≈ `0.883`, matching the
pre-existing (correct) prose. Also fixed `revision_v3/w1_seen_unseen_d1_rerun.py`, which had the
same slide-level bug in its own D0/D1 comparison, to compute and explicitly label both units; the
qualitative D0→D1 accuracy-drop finding survives at patient level (0.883→0.661 lung, 0.924→0.647
kidney). **`results/tss_only_fivefold.csv` and `manuscript/tables/tab_registry.tex` themselves are
NOT fixed** (out of this pass's scope; flagged as an open residual in `STATUS.md` and the tracker).

### 3e. Entity-type correction: IGC is not a commercial vendor

**Reviewer instruction:** do not call International Genomics Consortium a commercial vendor.
**Fix:** split the previous single `VENDOR_OR_CONSORTIUM` tag into `COMMERCIAL_BIOSPECIMEN_VENDOR`
(Indivumed, Cureline, ILSBio, Asterand — 11 TSS codes) and `NONPROFIT_RESEARCH_CONSORTIUM` (IGC —
5 TSS codes); `source_mapping.csv` and `source_mapping_review.md` corrected in place, marked
"Correction (post-review)"; the mapping-build script moved from a scratch directory into
`revision_v3/build_source_mapping.py` so the mapping is an actual reproducible, checked-in
artifact rather than a one-off computed outside the project.

### 3f. R05 resolved (not just labeled) before the "contains the site-only value" claim was kept

**Reviewer instruction:** solve the OOF/fixed-predictor issue before keeping the conclusion that
MIL bounds contain the analytic site-only benchmark. **Fix:**
`bounds_engine.fixed_collection_accuracy_bounds` implements the plan's Sect. 6.3 preferred
construction: 5 separate fixed predictors `f_0..f_4`, each bounded using only its own fold's test
cells, combined with declared patient-count weights `pi_k = n_k/N`. Real numbers (`results/
revision_v3/predictor_bounds.csv`): MIL-A `[0.3375, 0.9655]`, MIL-B `[0.3388, 0.9668]`,
mean-logistic `[0.3285, 0.9564]` — all materially wider than the pooled fallback (`width=0.628`
vs. `0.500`) and all three still contain the exact site-only value `0.500`. The manuscript's
claim now cites this fixed-collection number, not the pooled one.

### 3g. W3 and W4 implemented (reviewer items 4 and 5)

**W3:** `cabv_cli.py` v3 — `--target`/`--predictions`/`--predictor-type`/`--default-label`, two
separate output objects, validation via `bounds_engine` (`validate_target`, `validate_cell_
accuracy`, interval and predictor-declaration consistency checks). 11 tests in `test_cabv_cli.py`
(missing columns, negative/zero-sum weights, duplicate patient_id, 2 end-to-end smoke tests, 1
validation-failure smoke test). See `revision_v3/ARTIFACT_CONTRACT.md`.

**W4:** `inference_engine.py` — one estimand (`fold_label_standardized_gap`) and one resampling
scheme (`domain_cluster_bootstrap`, keeping a TSS domain's records together across every fold it
appears in) feeding both the CI and a bootstrap p-value. `test_fold_label_standardized_gap_
matches_reviewer_reference_on_mean_logistic` reproduces the reviewer's exact reference numbers
(pooled `0.1490107085`, standardized `0.1584010813`) to `1e-8`. Applied identically to MIL-A,
MIL-B and mean-logistic (`revision_v3/w4_inference_recompute.py`, `results/revision_v3/
inference_gap_recompute.csv`): standardized gaps `0.1325/0.1336/0.1584`, domain-cluster 95% CIs
`[0.018,0.272]/[0.018,0.254]/[0.010,0.263]`, bootstrap `p=0.024/0.024/0.038`. Paper's inference
section (Sect. 9) updated with this, explicitly noting Brier/NLL/Confidence are NOT re-derived
this way.

## 4. Full issue table (R01-R23)

See `revision_v3/issue_tracker.csv` — now with `engine_level`, `integration_level` and
`manuscript_level` columns as the reviewer required, so "fixed the function" and "fixed the paper"
are never conflated again. Summary: **R01, R02, R03, R04, R05, R06, R07, R08, R09, R10, R15, R19
FIXED** (7 of these newly fixed or re-verified this pass: R01/R02/R03/R04/R05/R06/R07/R08 — R09/
R10/R15/R19 unchanged from pass 1, no new reviewer finding against them); **R21, R23 IN_PROGRESS**
(genuinely blocked on user input / an ongoing discipline, not a deferred fix); **R11, R12, R13,
R14, R16, R17, R18, R20, R22 OPEN**, unchanged from pass 1, not reached.

## 5. Before/after (round 2 deltas only; round 1's table is preserved in this file's git-free
history via `pre_revision_sha256.txt` and is not repeated here)

| Quantity | After pass 1 (still wrong) | After pass 2 (this report) |
|---|---|---|
| `tab_consequence.tex` TSS-only row | `[0.436, 0.936]` (unchanged from pre-revision!) | `0.500 (exact, Prop.~2)` |
| `tab_consequence.tex` TSS-only pooled accuracy | not yet in this table at all | `0.883` (patient-level, matches existing prose) |
| MIL-A bound used for "contains 0.5" claim | pooled `[0.464,0.964]` | fixed-collection `[0.338,0.965]` |
| Pushforward omega (lung) | `0.0` (bug) | `0.102941...` (matches independent reference) |
| Pushforward omega (kidney) | `0.0` (bug) | `0.375758...` (matches independent reference) |
| IGC entity type | `VENDOR_OR_CONSORTIUM` (implies commercial) | `NONPROFIT_RESEARCH_CONSORTIUM` |
| D1 seen/unseen accuracy (lung, D0) | `0.862` (slide-level, unlabeled) | `0.883` (patient) / `0.862` (slide), both labeled |
| Table 4 accuracy gap p-value basis | site-permutation statistic (different estimand from the reported gap) | domain-cluster bootstrap of the SAME `fold_label_standardized_gap` statistic |
| CABV CLI | metadata-only, no target/predictions support | `--target`/`--predictions`/`--predictor-type`, validated, two output objects |

## 6. Experiments / computations run this pass

All deterministic re-derivations from already-collected data (no new model training, no new
randomized experiment requiring pre-registration — R23 discipline maintained):

| Computation | Runtime | Result |
|---|---|---|
| `w1_domain_resolution_audit.py` (fixed) | <5s | omega pushforward matches reviewer reference exactly |
| `w1_seen_unseen_d1_rerun.py` (fixed, dual-unit) | <5s | patient-level D0->D1 accuracy drop confirmed (0.883->0.661 lung) |
| `test_bounds_engine.py` (30 tests) | <1s | all pass |
| `w2_predictor_bounds_recompute.py` (fixed-collection added) | <5s | see Sect. 3f |
| `build_tables.py` (rewired) | <5s | `tab_consequence.tex` regenerated, verified clean |
| `test_inference_engine.py` (7 tests) | <2s | all pass, reviewer reference reproduced to 1e-8 |
| `w4_inference_recompute.py` (10,000-rep domain-cluster bootstrap x3 models) | ~5 min each, ~15 min total | see Sect. 3g |
| `test_cabv_cli.py` (11 tests) | ~4s | all pass |
| `tectonic paper.tex` (recompile after all edits) | <10s | 0 errors; 17 pages total, body now 15 pages (references pages 16-17) |
| Full suite `pytest soict_siteconfound/ -q` | ~6s | **69/69 pass** |

E5.1 (simulation), E5.2 (breadth audit), E5.4 (masking), E5.5 (named MIL) were **not run this
pass** — all available time went to the reviewer's explicit priority order (close Critical/Major
findings, then W3/W4) before any new P1 experiment, per their instruction "Sau W3/W4, tiếp tục P1
lõi ... nếu không có blocker thực tế." No blocker prevented continuing to E5.1/E5.2 except time
budget within this session; this is stated plainly rather than implied to be a hard blocker.

## 7. Novelty check

Unchanged from pass 1: no new novelty claim was added or removed this pass. The achievable-range
formalism (`A_{f,l}(s,y)`) introduced in theory.md v4 is a standard partial-identification
construction (Manski-style), applied to this project's specific estimand — not claimed as new
theory in itself.

## 8. Reproduction — exact commands run this pass, with real results

```
$ python3 soict_siteconfound/revision_v3/w1_domain_resolution_audit.py
lung   D1_source_name  ...  pushforward_omega=0.102941...
kidney D1_source_name  ...  pushforward_omega=0.375758...

$ python3 -m pytest soict_siteconfound/test_bounds_engine.py -q
30 passed

$ python3 soict_siteconfound/revision_v3/w2_predictor_bounds_recompute.py
... MIL-A (HIER): fixed-collection [0.3375, 0.9655] contains TSS-only exact value 0.5? True
... MIL-B (IER): fixed-collection [0.3388, 0.9668] contains TSS-only exact value 0.5? True
... mean-logistic: fixed-collection [0.3285, 0.9564] contains TSS-only exact value 0.5? True

$ python3 soict_siteconfound/build_tables.py
=== tab_consequence ===
MIL-A & 0.906 & 0.937 & 0.811 & [0.338, 0.965] & 0.628 \\
MIL-B & 0.897 & 0.930 & 0.798 & [0.339, 0.967] & 0.628 \\
TSS-only lookup & 0.883 & -- & -- & 0.500 (exact, Prop.~2) & n/a (exact) \\

$ python3 -m pytest soict_siteconfound/test_inference_engine.py -q
7 passed

$ python3 soict_siteconfound/revision_v3/w4_inference_recompute.py
MIL-A (HIER): standardized=0.132508 pooled=0.125728 CI95=[0.0175, 0.2721] p=0.0244
MIL-B (IER): standardized=0.133613 pooled=0.131591 CI95=[0.0179, 0.2545] p=0.0238
mean-logistic: standardized=0.158401 pooled=0.149011 CI95=[0.0096, 0.2626] p=0.0380

$ python3 -m pytest soict_siteconfound/test_cabv_cli.py -q
11 passed

$ python3 -m pytest soict_siteconfound/ -q
69 passed

$ cd soict_siteconfound/manuscript && /opt/anaconda3/bin/tectonic paper.tex
note: Writing `paper.pdf` (139.29 KiB)   # 0 errors, only underfull/overfull-hbox warnings
```

Every command above actually ran in this session; no command or result here is projected or
assumed.

## 9. Submission status

- Body: **15 pages** (pages 1-15 of the 17-page compiled PDF; references pages 16-17) — **3 pages
  over the 12-page budget**, up from 2 after pass 1. This is expected and authorized: the
  reviewer explicitly instructed not to trim until content is scientifically stable, and this
  pass added correctness-required text (two restated propositions, an inference-fix paragraph).
  A trim pass remains entirely undone.
- Author block: still placeholder. **Genuinely blocked on the user**; not fabricated.
- Page numbers: removed (verified pass 1, unaffected by pass 2's edits).
- `claim_evidence_matrix.md`: 2 of its ~30+ rows (E16, E17) patched to `SUPERSEDED` with the
  correction; the rest of the matrix was not re-audited this pass.

## 9b. E5.1 pilot (P1 core, run after W3/W4 per reviewer instruction to continue absent a blocker)

`revision_v3/e51_simulation_standardized_estimator.py`, config frozen before running
(`e51_config.json`), fixes R20: adds a direct cell-standardization estimator (via `bounds_engine`,
same engine as everywhere else) as a positive control alongside the existing pooled estimator and
independent oracle. 10-seed pilot (`revision_v3/E51_RESULTS.md` has full detail and Monte Carlo
SEs):

| rho | Pooled abs. error | Cell-standardized abs. error | Missing cells (of 16) |
|---:|---:|---:|---:|
| 0.00 | 0.0119 | 0.0116 | 0.0 |
| 0.25 | 0.0445 | 0.0106 | 0.0 |
| 0.50 | 0.1499 | 0.0110 | 0.0 |
| 0.75 | 0.2789 | 0.0109 | partial |
| 1.00 | 0.4764 | 0.2270 | 8.0 |

While support is complete, the standardized estimator's error is flat and small regardless of
confounding strength; once support fails (`rho=1`, matching the real lung/kidney registries'
structure), it correctly reports a wide interval (width `0.500`, matching theory exactly) instead
of a misleadingly precise wrong number. **This is a pilot (n=10 seeds, not a final/headline run)
and is not yet incorporated into the manuscript.** E5.2 was assessed and not started (requires a
local Patho-Bench clone not present in this environment; scoped out of this session rather than
attempted shallowly). E5.4/E5.5 not attempted this pass either.

## 10. Outstanding

**Needs the user:** real author names/affiliations/funding (R21) — flagged once, not repeated.

**Next in priority order if continued** (per the reviewer's own instruction to proceed past W3/W4
into P1-core experiments absent a real blocker):
1. E5.1 (simulation with a correctly-targeted estimator as positive control) and E5.2 (Patho-Bench
   4-state provenance audit) — neither was reached this pass.
2. Extend the W4 fix (one estimand, domain-cluster resampling) to Brier/NLL/Confidence, or
   explicitly retire those secondary-family claims if the extension is not completed in time.
3. Fix `results/tss_only_fivefold.csv` / `manuscript/tables/tab_registry.tex`'s slide-vs-patient
   unit issue found in Section 3d (currently only worked around in `table_consequence`, not fixed
   at the source).
4. Full `claim_evidence_matrix.md` rewrite (W6) once W4/W5 stabilize further.
5. Trim the manuscript to 12 pages — only after the above stabilize, per explicit instruction.
6. W7 (commit-pinned reproduction runner, clean-environment smoke test).

This report, like pass 1's, is written so a reviewer can check every claim against a named
artifact. Where this pass itself could not verify something (Brier/NLL, the full negative-test
matrix, E5.1/E5.2), that is stated as not done, not implied to be fine.
