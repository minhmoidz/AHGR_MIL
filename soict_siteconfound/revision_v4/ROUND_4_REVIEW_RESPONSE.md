# Round 4 Review Response — CABV / SOICT 2026 Submission

**Date:** 2026-09-08
**Scope:** Remediation of five reviewer finding categories (H1–H5) on top of the
already-closed Round 2/Round 3 findings (G1–G6, see `ROUND_3_REVIEW_RESPONSE.md`).
This round did NOT redo Round 3's correct fixes; it fixed newly-identified issues in
the finite-reference engine, the manuscript/CLI contract, reproduction hygiene,
provenance accuracy, and the acceptance gate itself.

**Snapshot taken before any edit:** `snapshots/pre_round4_review_20260908/`
(`rsync -a --exclude=cache --exclude=results --exclude=figures --exclude=__pycache__
--exclude=.pytest_cache`, matching the exclusion pattern of the pre-existing
`pre_revision_v4_20260906` snapshot).

**Test suite (authoritative, re-run after every change in this document):**
```
python3 -m pytest soict_siteconfound/ -q
```
`119 passed in ~10s` (was 108 at the start of this round: +8 H1 regression tests in
`test_confidence_set_engine.py`, +3 H3 reproduction tests in
`test_build_tables_e6_reproduction.py`).

**Clean reproduction directory (fresh, no prior-round leftovers):**
`results/revision_v4_round4/`, produced end-to-end by
```
bash run_pipeline_v3.sh --mode full --stage revision_v4
SOICT_E6_RESULTS_DIR=revision_v4_round4 python3 -m soict_siteconfound.build_tables
cd manuscript && tectonic paper.tex
python3 revision_v4/build_lineage_manifest.py --results-dir results/revision_v4_round4
```
Lineage manifest: `results/revision_v4_round4/lineage_manifest.json`
(`git_commit=055cbd8e2fa1271a34dd437e5f88c5107b956725`, `dirty=True` — expected, since
this round's own edits are uncommitted at the time this report was written).

---

## H1 — Finite-Reference Engine Correctness

### Reproduction (before fix)
The user-supplied counterexample was reproduced directly with a minimal Python
snippet: two slides in one cell, one revealed (correctness known), one hidden with
its correctness stored as `NaN` rather than absent. The OLD
`finite_reference_weights.py` computed cell counts via
`df.groupby("cell").agg(n_patches="count", n_correct="sum")` on a single table that
mixed reference metadata and outcome columns. Pandas' `.count()` silently excludes
`NaN` rows, so the hidden slide's patches were dropped from `n_patches` entirely —
the sensitivity envelope collapsed to `[1.0, 1.0]` (width 0) instead of the correct
`[0.5, 1.0]` (width 0.5).

### Root cause
`.count()`-over-a-correctness-column conflates "this row doesn't exist" with "this
row's correctness happens to be `NaN`." There was also no structural barrier
preventing the auditor function from reading hidden correctness at all — it relied
on the caller's discipline (masking before the call), not on the data model.

### Fix
`revision_v4/finite_reference_weights.py` was rewritten to take two structurally
separate tables:
- `reference_metadata`: one row per reference-collection item, IDs only (`cell`,
  `slide_id`, `patch_id`) — **never carries a correctness column**.
- `revealed_outcomes`: one row per item belonging to a *declared-revealed* slide,
  carrying `correct` — items not in this table are, by construction, unobservable to
  the function; there is no code path that can read a hidden item's correctness,
  regardless of what value (if any) is stored for it upstream.

Both tables are validated: unknown revealed slide IDs raise; duplicate items in
either table raise; `revealed_outcomes` must exactly cover the revealed slides'
items in both directions (`ValueError` if missing, `ValueError` if it contains
extra/unrequested items); correctness values must be exactly 0 or 1.

A new shared function, `confidence_set_engine.compute_finite_reference_envelope()`,
was extracted from `confidence_set_engine.py`'s own Output-3 block and is now called
by *both* `finite_reference_weights.py` and `confidence_set_engine.py`, so the two
engines cannot silently diverge on empty-cell or missing-data handling. A
target-positive cell with zero reference items returns status `NOT_DEFINED` and
`None` for the envelope — never a numeric `[0,1]`-derived value.

### Wiring into real call sites (not just a standalone helper)
- `revision_v4/e6_camelyon_protocol.py`'s mixed-subsampling scenario now builds
  `reference_metadata`/`revealed_outcomes` from `df_ref` and calls
  `compute_finite_reference_bounds(reference_metadata=..., revealed_outcomes=...)`.
- `revision_v4/run_e8_experiment.py`'s `BudgetedAuditor` (in `budgeted_audit.py`)
  uses the same fixed engine.
- A source-inspection regression test
  (`test_h1_e6_and_e8_share_the_fixed_engine`) asserts via `inspect.getsource` that
  `finite_reference_weights.py` actually calls
  `compute_finite_reference_envelope`, guarding against a future regression back to
  duplicated logic.

### Tests (new, all pass)
`test_confidence_set_engine.py`, 8 new tests:
`test_h1_hidden_outcome_absent_vs_present_gives_identical_bounds`,
`test_h1_unknown_revealed_slide_id_raises`,
`test_h1_duplicate_reference_items_raises`,
`test_h1_missing_revealed_correctness_raises_not_silently_dropped`,
`test_h1_extra_unrequested_outcome_raises`,
`test_h1_invalid_correctness_value_raises`,
`test_h1_empty_reference_cell_is_not_defined_not_zero_one`,
`test_h1_e6_and_e8_share_the_fixed_engine`.

### Numerical before/after
| Scenario | Before (buggy) | After (fixed) |
|---|---|---|
| Hidden item correctness stored as `NaN` | `[1.0, 1.0]` width **0** (wrong) | `[0.5, 1.0]` width **0.5** (correct) |
| Hidden item correctness stored as 0 | `[0.5, 1.0]` width 0.5 (accidentally correct) | `[0.5, 1.0]` width 0.5 (correct, now structurally guaranteed) |
| Hidden item omitted from table entirely | Not representable in old 1-table API | `[0.5, 1.0]` width 0.5 — identical to the NaN case, by construction |
| Real E6 mixed-subsampling reference (28 slides, 2 missing cells, 1 revealed/cell) | (never wired to real path pre-fix; helper existed but E6 called nothing) | `[0.3217605307, 0.9984271973]` width `0.6766666667` — matches reviewer-supplied reference to full float precision |

### Status
- **Engine:** VERIFIED (16/16 tests in `test_confidence_set_engine.py`).
- **Integration (E6, E8):** VERIFIED — actually executed, not just unit-tested; see
  commands below.
- **Artifact:** VERIFIED — `results/revision_v4_round4/external_masking_results.csv`
  and `acquisition_summary.csv` regenerated from the fixed engine.
- **Manuscript:** VERIFIED — see H2 (the manuscript's description of NOT_DEFINED and
  the finite-reference construction now matches this engine).

### Commands run / runtime
```
python3 -m pytest soict_siteconfound/test_confidence_set_engine.py -q   # 0.4s, 16 passed
python3 revision_v4/e6_camelyon_protocol.py --output-dir results/revision_v4_round4   # 12.26s
python3 revision_v4/run_e8_experiment.py --output-dir results/revision_v4_round4 \
  --input-dir results/revision_v4_round4                                # a few seconds
```

---

## H2 — Manuscript Must Match CLI/Inference Scope

### Reproduction (before fix)
- `grep -rn "confidence_set_engine" cabv_cli.py` → **zero matches**, confirming the
  paper's claim that the CLI constructs a Clopper–Pearson confidence set was false.
- `paper.tex` §3 said a confidence set "is not constructed here," while (pre-fix) §4
  described the CLI as constructing exactly that — a direct self-contradiction.
- §7.2's Table 3 prose said certain predictors were "not distinguishable from a
  trivial site-only rule," which overclaims beyond what interval containment
  supports, and applied a Clopper–Pearson-style claim to a 5-fold OOF ensemble
  without stating the fixed-predictor assumption that construction requires (which
  does not hold when a TSS's patients split across folds, each fold fitting its own
  sub-model).
- §7.4 used `EMPTY_TARGET` and the finite-reference engine's `NOT_DEFINED` status
  interchangeably in one sentence, which are genuinely different concepts (confirmed
  by checking `target_frontier.csv` directly: `EMPTY_TARGET` appears once,
  `VALID_RESTRICTED_TARGET` nine times, neither of which maps onto
  `NOT_DEFINED`, a status emitted only by the finite-reference/confidence-set
  engines for a target-positive, zero-reference-item cell).

### Fix
- §3 (Setting): separated "well-posed given the full population law" from
  "recoverable from the observed part of $P$ alone" (identification) before
  invoking $R_Q$ as "a functional of $P$ alone."
- §3 (Corollary — identified region): added the explicit justification that
  "sharp" here means simultaneous attainability under variation independence, which
  holds by construction because distinct $(S,Y)$ strata impose no shared constraint
  on each other's compatible full-data completions; the plug-in-estimator remark now
  reads: constructing an actual confidence interval "would need an explicit sampling
  model on top of it, which this corollary does not add. Sect. 4 describes a
  separate, stronger-assumption module that does construct one..." — resolving the
  §3/§4 contradiction by making §3's disclaimer local and precise, and §4 accurate.
- §4 (CABV): removed the false claim that `cabv_cli.py` constructs the confidence
  set; added an explicit paragraph stating `confidence_set_engine.py` is a separate,
  standalone module invoked directly by Sect. 5's simulation (not by the CLI),
  constructs $C_Q$ via Clopper–Pearson–Bonferroni ($\alpha/|\mathcal{O}|$) under
  *stated* assumptions (fixed predictor, $Q$ fixed a priori, independent within-cell
  Bernoulli outcomes, declared $[a_c,b_c]$ elsewhere), and that a separate
  finite-reference variant of the same module handles a fixed, partially-revealed
  collection (Sect. 5) — the two guarantees are never reported under one name.
- §5: added a new subsection, "Finite-Sample Confidence Sets: A Calibration Check,"
  reporting E7's corrected numbers and explicitly stating why this module is *not*
  applied to the real OOF classifiers.
- §7.2: replaced "not distinguishable from a trivial site-only rule" with a
  containment-only statement; removed the inappropriate Clopper–Pearson application
  to the 5-fold OOF ensemble, replacing it with an explicit statement of the failed
  fixed-predictor assumption.
- §7.4: named `NOT_DEFINED` explicitly for the zero-reference-item case and
  distinguished it from `EMPTY_TARGET` (restricted-domain target, computed but not
  used in this paper's reported results).

### Self-caught error during this fix
While drafting the §7.4 EMPTY_TARGET/NOT_DEFINED fix, a first draft cited
`Sect.~\ref{sec:reporting}` as discussing restricted targets; `grep` confirmed
`sec:reporting` is the unrelated "Reporting Recommendations" section and does not
discuss restricted targets. The false cross-reference was removed before the
manuscript was finalized, and the replacement wording was independently verified
against `target_frontier.csv`.

### Status
- **Manuscript:** VERIFIED — recompiled cleanly, 0 `??` references (checked via
  pypdf full-text extraction: `full.count('??') == 0`).
- **Contract vs. code:** VERIFIED — `cabv_cli.py` genuinely has zero
  `confidence_set_engine` references; the manuscript now says this explicitly rather
  than implying otherwise.
- **Residual:** the manuscript's chosen contract is "describe the confidence-set
  module as a separate API," not "wire it into the CLI." No CLI code changes were
  made or are needed for H2; this was a documentation-only fix once the correct
  contract was chosen.

---

## H3 — Clean Reproduction, No Fallback to Stale Results

### Reproduction (before fix)
- `e6_camelyon_protocol.py` and `run_e8_experiment.py` both hardcoded
  `OUTPUT_DIR = "soict_siteconfound/results/revision_v4_round3"` at module level;
  `--full-out-dir` on the outer shell script had no effect on where these scripts
  actually wrote.
- `build_tables.py`'s `table_e6_masking()` tried, in order: a round-3 path, then a
  hardcoded literal fallback, then a round-2 path — silently succeeding on whichever
  one existed, which would mask a genuinely broken/missing current-round artifact.
- `run_e8_experiment.py` wrote `protocol_frozen.json` at the END of
  `run_e8_round3_pipeline()`, after all four acquisition policies had already run —
  a retrospective description, not a prospective freeze.
- `run_pipeline_v3.sh`'s `revision_v4` full-mode stage called E7 with no
  `--output-dir` flag at all (found during this pass, not previously known),
  meaning even after E6/E8 were fixed, E7 alone would still silently write to the
  hardcoded round-3 default.

### Fix
- `e6_camelyon_protocol.py`: `run_e6_round2_pipeline(output_dir=..., parquet_path=...,
  feature_cache=..., mixed_subsample_seed=...)`, with an `argparse` `__main__` block
  exposing all four. Prints an explicit `[E6] REPRODUCTION MODE: cached-feature
  reproduction ... NOT a fresh image->feature extraction run` line.
- `run_e8_experiment.py`: `run_e8_round3_pipeline(output_dir=..., input_dir=...,
  n_seeds=..., max_budget=...)`; `input_dir` defaults to `output_dir` but raises
  `FileNotFoundError` with an explicit "does not fall back to any other round's
  directory" message if `external_predictions.parquet` isn't found there.
- `e7_simulation_calibration.py`: added `--output-dir` to its existing
  `run_e7_round2_calibration(output_dir=...)` parameter (the function already
  accepted it; only the CLI wiring was missing) — found and fixed in this pass.
- `build_tables.py::table_e6_masking()`: reads exactly one directory,
  `os.environ.get("SOICT_E6_RESULTS_DIR", "revision_v4_round4")`; raises
  `FileNotFoundError` ("This build does not fall back to any other round's
  directory") if the artifact is missing there. The old 3-way fallback chain was
  fully removed.
- `run_e8_experiment.py`: `protocol_frozen.json` is now written BEFORE the policy
  loop, capturing `git_commit` (via `subprocess.check_output(["git", "rev-parse",
  "HEAD"])`) and a `frozen_before_run_utc` timestamp, plus an explicit
  `retrospective_amendment_note` field disclosing that round 3's equivalent file was
  written post-hoc using the same unmodified values — not backdated, but honestly
  labeled as a retrospective description of a prior run.
- `run_pipeline_v3.sh`: added `REVISION_V4_OUT_DIR` variable and
  `--revision-v4-out-dir` flag; the `revision_v4` full-mode stage now passes
  `--output-dir`/`--input-dir` to E6, E7 (the missing flag fixed), and E8, then
  builds the lineage manifest, then exports `SOICT_E6_RESULTS_DIR` for the
  subsequent `tables` stage.
- New `revision_v4/build_lineage_manifest.py`: chains SHA-256 hashes for inputs
  (parquet + feature cache) → code (8 engine/protocol/table-builder files) → results
  (every csv/parquet/json under the results dir) → tables (`tab_e6*.tex`) →
  manuscript PDF, plus `git_commit`/dirty flag. Its own `note` field discloses that
  table/PDF hashes are only meaningful if rebuilt AFTER `build_tables.py` + tectonic
  have run against the same results dir — and this report's final manifest WAS built
  after that full chain (see the top of this document).

### Clean reproduction, actually executed
```
bash run_pipeline_v3.sh --mode smoke --stage revision_v4     # 0.86s+0.40s, 21 unit tests
bash run_pipeline_v3.sh --mode full --stage revision_v4      # full E6->E7->E8->lineage
SOICT_E6_RESULTS_DIR=revision_v4_round4 python3 -m soict_siteconfound.build_tables
cd manuscript && rm -f paper.aux paper.bbl paper.blg paper.out paper.log && tectonic paper.tex
python3 revision_v4/build_lineage_manifest.py --results-dir results/revision_v4_round4
```
This is the actual shell script being executed end-to-end (not just the underlying
Python scripts called directly) — confirming `--output-dir`/`--input-dir` genuinely
propagate through the runner, not merely through hand-invoked Python.

All outputs from this full-mode shell run were verified byte-identical to
separately, manually-invoked runs of the same scripts (E7's CSV is byte-identical to
the round-3 committed CSV; E8's `acquisition_summary.csv` is numerically identical
to round 3's committed file for all 4 policies), confirming determinism and that no
silent parameter drift occurred between the round-3 and round-4 reproductions.

### Tests (new)
`test_build_tables_e6_reproduction.py`, 3 tests:
`test_missing_required_e6_artifact_fails_loudly` (no artifact anywhere under a temp
root → `FileNotFoundError`, never an empty/stale table),
`test_stale_round3_artifact_does_not_rescue_a_round4_run` (a round-3 artifact
present on disk must NOT be picked up when round 4 is requested — this is exactly
the round-3 fallback bug), `test_table_reflects_exactly_the_round_directory_data`
(the generated LaTeX rows must match the requested round's numbers, not any other
round's numbers that also exist on disk).

### Residuals
- H3 item 1 (explicit input/output/config roots per stage) is done for E6/E7/E8;
  the earlier pipeline stages (`metadata`, `bounds`, `simulation`, `inference`) were
  not touched this round — out of scope for H1–H5, which target only the
  revision-v4 (E6/E7/E8) experiments.
- H3 item 5 ("config genuinely controls Q/weighting/masks/seeds/policies/budget/
  costs/censoring/metrics") was verified for output-directory routing and the
  mixed-subsample seed specifically (now a CLI arg, previously hardcoded to `999`
  inside the function); a full audit of every other parameter's CLI-exposure was not
  separately re-verified this round beyond what the existing round-2/3 argparse
  surface already covers.

### Status
- **Runner:** VERIFIED — executed via the actual shell script, not simulated.
- **Table builder:** VERIFIED — fails loudly, tested at the subprocess/unit level.
- **Lineage manifest:** VERIFIED — produced after the full chain, contents spot-checked.
- **Protocol freeze:** VERIFIED as "prospective going forward, retrospective
  amendment disclosed for the round-3 file" — not backdated.

---

## H4 — Provenance and CURRENT_STATUS Accuracy

### Reproduction (before fix)
`results/revision_v4_round3/slide_provenance_manifest.csv`'s `n_patches` column had
`value_counts() == {0: 97}` — every single slide showed 0 patches, even though
22,402 real patches exist. Root cause: `external_split_manifest.csv` had no
`n_patches` column at all (`columns = ['slide_id', 'patient_id', 'medical_center',
'split']`), and `generate_provenance_manifest()`'s row-building used
`int(r["n_patches"]) if "n_patches" in r else 0` — silently defaulting to 0 instead
of raising when the column was absent.

Separately (not user-flagged, found via this round's own H5 diligence — see below),
`CURRENT_STATUS.md`'s E7 section stated numbers that did not match the actual
`e7_simulation_calibration.csv` artifact when that script was re-run unmodified
(widths off by 0.03–0.14 per regime; S5's stated probability range was wrong).
Rerunning produced a byte-identical CSV to the already-committed one, confirming
this was a documentation-sync failure, not a reproducibility failure.

Also (user-flagged, H4 item 5): `CURRENT_STATUS.md`'s Author Block row claimed
placeholder author names were present "as required for blind review." Cross-checked
against `SOICT2026_10DAY_STRENGTHENING_PLAN.md`, which states SoICT 2026 is
single-blind (citing the venue's own submission page) — the claim was backwards.

### Fix
- `revision_v4/e6_camelyon_protocol.py::create_patient_disjoint_splits()`: computes
  real per-slide patch counts via `df_meta.groupby("slide_id").size()`, merges them
  into the slide/patient/split table, and asserts
  `slide_splits["n_patches"].notna().all()` and that the summed `n_patches` equals
  `len(df_meta)`.
- `revision_v4/build_provenance_manifest.py::generate_provenance_manifest()`: raises
  `ValueError` if the `n_patches` column is absent, raises `ValueError` if any value
  is `NaN`, and — given an optional `expected_total_patches` — raises `ValueError` if
  the summed `n_patches` doesn't match. No `else: 0` fallback remains anywhere in
  this function.
- `CURRENT_STATUS.md`: E7 section numbers corrected to match the verified,
  reproducible artifact (widths/coverages listed exactly per regime in the H1/H2/H3
  sections above); the discrepancy and verification method are documented inline.
  Author Block row rewritten to correctly state SoICT 2026 is single-blind and the
  placeholder is pending real user-supplied information, not a venue requirement —
  the user is not asked to supply it now, and no name/affiliation was fabricated or
  inferred.
- The historical `ROUND_3_REVIEW_RESPONSE.md` record was **not** rewritten (it is a
  dated historical document); it is left as-is, with the correction living in
  `CURRENT_STATUS.md` (current state) and this report (round-4 change log) instead.

### Numerical before/after
| Item | Before | After |
|---|---|---|
| `slide_provenance_manifest.csv` n_patches sum | 0 (97 slides all at 0) | 22,402 (matches total patch count exactly; 0 slides at 0) |
| CURRENT_STATUS.md E7 S1 width | 0.4659 (stale) | 0.5044 (matches artifact) |
| CURRENT_STATUS.md E7 S6 coverage / width | 0.9855 / 0.4664 (stale) | 0.9930 / 0.2758 (matches artifact) |
| CURRENT_STATUS.md E7 S5 stated probabilities | 0.01/0.99 (wrong) | 0.02/0.98 (matches artifact) |
| Author Block framing | "required for blind review" (backwards) | Single-blind venue; placeholder pending real user input |

### Preserved distinctions (verified still intact after the fix)
- CAMELYON17-verified (23 biological patients from 29 multi-node slides) vs.
  CAMELYON16-NOT_ASSESSED (68 individual slides, no public patient ID) — both
  `CURRENT_STATUS.md` and the manifest continue to state this explicitly; "91
  derived grouping keys" is never described as "91 independent patients" anywhere
  checked in this round.
- No auto-fill of author names/affiliations/funding/conflicts occurred; no
  submission, publication, or GPU-rental action was taken.

### Status
- **Code:** VERIFIED — `n_patches` fix confirmed against real data (sums to 22,402).
- **Documentation:** VERIFIED — `CURRENT_STATUS.md` fully synced to round-4 artifacts
  (E6, E7, E8, G2, G3, Author Block sections all updated).
- **Historical record:** intentionally left unmodified per the "don't rewrite
  history" discipline; the correction is cross-referenced, not silently applied.

---

## H5 — Scientific / Manuscript Acceptance Gate

### Adverse/negative results kept
- E8: `uniform_groups` and `uniform_cells` remain the two *worse*-performing
  policies (higher AUWBC, more slides needed) and are reported alongside the two
  better ones — no policy is dropped from the table to make the comparison look
  cleaner.
- E7: S6 (clustered dependence stress) is the one regime where point coverage falls
  below 100% (0.9930) — retained and reported, not smoothed over.
- The historical `ROUND_3_REVIEW_RESPONSE.md` numeric error (wrong `uniform_cells`
  AUWBC and wrong patch-weighted columns) was disclosed with strikethrough
  annotations rather than silently corrected, so the before/after remains auditable.

### All E8 baselines reported, no engineered winner
`acquisition_summary.csv` (round 4, `results/revision_v4_round4/`):
```
policy,mean_auwbc_primary,std,mean_auwbc_sensitivity,std,...,budget_for_completion
uniform_groups,0.0305,0.0035,0.0305,0.0035,...,2.3
uniform_cells,0.0275,0.0034,0.0275,0.0034,...,2.1
missing_cell_prioritized,0.0270,0.0024,0.0270,0.0024,...,2.0
target_weighted,0.0280,0.0024,0.0280,0.0024,...,2.0
```
`missing_cell_prioritized` has the lowest mean AUWBC, but `target_weighted` is
within one pooled standard deviation of it and is explicitly labeled a heuristic
without a claimed theoretical-optimality or uniform-superiority result (both
`CURRENT_STATUS.md` and `paper.tex` §7.4 state this). No policy is called a
"winner"; all four numbers are reported side by side.

### Whole-cell containment vs. population confidence coverage — distinguished
- §7.4 (masking, E6): deterministic containment under fixed reference-collection
  masking is described as an arithmetic bounding property (F11 in the claim-evidence
  matrix), never as statistical coverage.
- New §5 subsection (E7): population confidence-set coverage (Clopper–Pearson–
  Bonferroni, Monte Carlo-verified) is reported separately, with its own stated
  assumptions, and explicitly stated as NOT applied to the real OOF classifiers.

### Tables and PDF regenerated after H1–H4
`build_tables.py` was re-run with `SOICT_E6_RESULTS_DIR=revision_v4_round4` after
all H1/H3/H4 code fixes; `tab_e6_masking.tex`'s mixed-subsampling row now reads
`[0.322, 0.998]` width `0.677`, matching `paper.tex`'s cited numbers exactly.
`paper.tex` was recompiled via `tectonic` from a clean state (`.aux`/`.bbl`/`.blg`/
`.out`/`.log` removed first).

### Page budget — verified, no font/margin/spacing tricks
```python
from pypdf import PdfReader
r = PdfReader('paper.pdf')
len(r.pages)                     # 15
r.pages[11].extract_text()[-300:]  # page 12 ends with the Conclusion's last sentence
r.pages[12].extract_text()[:200]   # page 13 opens with "Disclosure of Interests...References"
full.count('??')                 # 0
```
Page 12 ends with the Conclusion; "Disclosure of Interests" and the start of
References both appear on page 13's opening text (confirmed no page-break gap
between them). Achieved via prose/table-caption trimming only (all 5 table captions
shortened; several body paragraphs and the Conclusion trimmed) — no `\small`,
margin, or spacing-package changes were introduced. This matches the discipline
established in the prior round: shortening table captions has an outsized effect on
page-break scheduling relative to equivalent body-prose cuts.

### Full test suite — actual current count
```
python3 -m pytest soict_siteconfound/ -q
119 passed in ~10s
```
(Not hardcoded — this is the literal output of the command re-run immediately
before this report was finalized.)

### Residual issues / withdrawn or changed claims
- **Withdrawn:** "not distinguishable from a trivial site-only rule" (§7.2) —
  replaced with containment-only language; no claim of statistical
  indistinguishability survives.
- **Corrected, not withdrawn:** the E8 `uniform_cells` AUWBC in
  `ROUND_3_REVIEW_RESPONSE.md` (0.0287 → 0.0275) and every patch-weighted column in
  that same historical table — verified this error never propagated into
  `paper.tex` or `CURRENT_STATUS.md` before this round (both already cited the
  correct 0.0270/0.0280/0.0305 numbers).
- **Open, disclosed limitation (not a defect):** the coincidental equality of
  primary/sensitivity AUWBC across all 4 E8 policies is a real property of this
  specific dataset's 2 initially-missing cells (uniform per-slide patch counts), not
  a general guarantee — stated explicitly in `CURRENT_STATUS.md` and the
  claim-evidence matrix (I3) so a reader does not mistake it for a general property
  of the method.
- **Not done this round (explicitly out of scope for H1–H5):** no new encoder,
  dataset, or training family was opened, per the time-priority instruction.

---

## Cross-Cutting Verification Summary

| Category | Engine | Integration | Artifact | Manuscript |
|---|---|---|---|---|
| H1 (finite-reference engine) | VERIFIED | VERIFIED | VERIFIED | VERIFIED |
| H2 (manuscript/CLI contract) | N/A | VERIFIED (no code change needed) | N/A | VERIFIED |
| H3 (clean reproduction) | N/A | VERIFIED | VERIFIED | N/A |
| H4 (provenance/status accuracy) | VERIFIED | VERIFIED | VERIFIED | VERIFIED (CURRENT_STATUS.md) |
| H5 (acceptance gate) | N/A | N/A | VERIFIED | VERIFIED |

No item in this table is marked VERIFIED on the basis of newly-written-but-unexecuted
code; every VERIFIED row above corresponds to an actual command run and an actual
artifact or test result inspected during this session, listed under each section's
"Commands run" / "Reproduction" text.

---

## What Remains (deliberately not done this round)

1. A full, exhaustive line-by-line audit of every E6/E7/E8 numeric citation in
   `paper.tex` against the round-4 artifacts — spot-checks covered the mixed-
   subsampling row, the E7 regime table, and the E8 policy table, but not literally
   every inline number in prose.
2. CLI-argument exposure for the earlier pipeline stages (`metadata`, `bounds`,
   `simulation`, `inference`) — untouched, out of scope for H1–H5.
3. The single permitted small expansion (E8 across multiple initial masks with a
   frozen protocol and complete baselines) has **not** been started. Per the
   time-priority instruction, this round's fix work is now complete; the expansion
   is proposed here for the user's go-ahead, not silently implemented:
   - Scope: rerun E8's `BudgetedAuditor` starting from 3–4 different initial
     missing-cell masks (not just the single mixed-subsampling mask used so far),
     with the SAME frozen protocol (seeds, policies, budget, costs) applied
     identically across masks, reporting all 4 policies' AUWBC per starting mask
     with no cherry-picking of a favorable one.
   - Explicitly NOT included: no new encoder, no new dataset, no new training run.
