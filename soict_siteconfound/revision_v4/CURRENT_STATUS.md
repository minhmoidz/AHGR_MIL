# SOICT 2026 CABV Submission — Current Status (Revision v4 Round 4, 2026-09-08)

This document reflects the operational and scientific state of the CABV framework following the complete remediation of Independent Review Round 2 Findings G1–G6 (Round 3) and Round 4 Findings H1–H5 across Theory, Integration, Artifacts, and Manuscript. See `ROUND_4_REVIEW_RESPONSE.md` for the full per-item reproduction/root-cause/fix/test record; this document states only the current, post-fix numbers.

---

## 1. Readiness & Verification Summary

| Verification Item | Status | Concrete Evidence |
|---|---|---|
| **Test Suite** | **119/119 PASS** | `python3 -m pytest soict_siteconfound/ -q` executes in ~10s (108 round-3 tests + 8 new H1 regression tests in `test_confidence_set_engine.py` + 3 new H3 reproduction tests in `test_build_tables_e6_reproduction.py`). |
| **H1: Finite-Reference Engine Correctness** | **VERIFIED (Round 4)** | Reviewer counterexample reproduced and fixed: `finite_reference_weights.py`'s `.groupby(...).agg(n_patches="count")` silently dropped `NaN`-valued hidden correctness, collapsing the sensitivity envelope to width 0 instead of 0.5. Rewritten to take two structurally separate tables (`reference_metadata`: IDs only; `revealed_outcomes`: correctness for revealed items only) so hidden correctness cannot be read at all, sharing `compute_finite_reference_envelope()` with `confidence_set_engine.py`. Wired into the real E6 mixed-subsampling call site and E8's `BudgetedAuditor`. Bounds re-verified on reference: $[0.3217605307, 0.9984271973]$ (width $0.6766666667$), matching the round-3 number to full float precision after the rewrite. |
| **G2 / H4: Patient Provenance & Counts** | **VERIFIED (Round 4 correction)** | Manifest counts dynamically verified from `results/revision_v4_round4/slide_provenance_manifest.csv`: 97 slides, 91 derived grouping keys. Train (42 slides, 41 keys), Val (27 slides, 25 keys), Reference (28 slides, 25 keys). 29 CAMELYON17 slides mapped to 23 verified biological patients; 68 CAMELYON16 slides mapped to slide units with patient identity `NOT_ASSESSED`. Zero partition leakage across derived keys. **Round-4 fix:** `n_patches` was 0 for all 97 slides in the round-3 manifest (the split manifest carried no `n_patches` column and the old code silently defaulted missing values to 0); fixed by computing real per-slide patch counts from metadata and hard-raising instead of defaulting — `n_patches` now sums to 22,402, matching the total patch count exactly, with 0 slides at 0. "91 derived grouping keys" is never equated with "91 independent patients": 68 of them are single CAMELYON16 slides with no verified patient identity. |
| **G3 / H1 / H3: E8 Dual-Weighting, Policy Reporting & Protocol Freeze** | **VERIFIED (Round 4 correction)** | Implemented both slide-equal primary and patch-weighted sensitivity via the round-4-fixed shared module. Pool exhaustion does not inflate `actual_budget_spent`. Transparently reports all 4 policies without an engineered "winner": `missing_cell_prioritized` AUWBC $0.0270 \pm 0.0024$, `target_weighted` AUWBC $0.0280 \pm 0.0024$, `uniform_cells` AUWBC $0.0275 \pm 0.0034$ (round-3's own report table wrongly stated $0.0287$ here — confirmed a documentation error, not an engine bug, via a synthetic 10-vs-100-patch counter-test), `uniform_groups` AUWBC $0.0305 \pm 0.0035$. **Round-4 fix:** `protocol_frozen.json` is now written BEFORE the acquisition-policy loop runs (captures `git_commit` + a UTC timestamp), not retrospectively after the run completed as in round 3; an explicit `retrospective_amendment_note` discloses that round 3's equivalent file was written post-hoc using the same unmodified values. |
| **H2: Manuscript/CLI Scope Contract** | **VERIFIED (Round 4)** | `paper.tex` §4 no longer claims the CLI (`cabv_cli.py`) constructs a confidence set — verified via `grep` that the CLI has zero references to `confidence_set_engine`. The module is now described as a separate, standalone component invoked directly by the Sect. 5 simulation, with explicit stated assumptions (fixed predictor, fixed declared $Q$, independent within-cell Bernoulli outcomes) and an explicit statement of why it is NOT applied to the real 5-fold OOF ensemble. "Not distinguishable from" replaced with containment-only language throughout §7.2. `EMPTY_TARGET` (restricted-domain target) and `NOT_DEFINED` (finite-reference zero-reference-cell) are now named and distinguished explicitly in §7.4, never conflated. |
| **G4: Finite Reference Spec Validation** | **VERIFIED** | `compute_cabv_confidence_set` validates integer counts, $0 \le k_c \le n_c \le N_c$, target-cell completeness, slide-mean mode, and empty reference target cells as `NOT_DEFINED`. Counterexample fixed (round 2); H1 above closes the remaining gap where hidden-correctness handling could bypass this validation entirely. |
| **G5 / H3: Runner Order, Clean Reproduction & Lineage** | **VERIFIED (Round 4)** | `run_pipeline_v3.sh --mode full --stage revision_v4` genuinely controls where E6/E7/E8 write via `--output-dir`/`--input-dir` (E6/E8 previously hardcoded their paths; E7 was found during this pass to be missing the `--output-dir` flag entirely despite the script's own `REVISION_V4_OUT_DIR` variable — fixed). `build_tables.py`'s `table_e6_masking()` reads exactly one directory via `SOICT_E6_RESULTS_DIR`, with the old 3-way silent fallback (round3 → hardcoded literal → round2) fully removed; it now raises `FileNotFoundError` on a missing artifact. A lineage manifest (`results/revision_v4_round4/lineage_manifest.json`) chains input→code→result→table→PDF SHA-256 hashes plus `git_commit`. The full shell script (not just direct Python calls) was executed end-to-end into a fresh `results/revision_v4_round4/` directory; all outputs are byte-identical to manually-run versions, confirming determinism. |
| **G6: Manuscript & PDF Verification** | **VERIFIED (Round 4)** | Section 7.4, Table 5, caption, and claim-evidence matrix updated with round-4 numbers. New §5 subsection reports E7's corrected calibration results. PDF recompiled via tectonic: 15 pages total, body (through Conclusion) + Disclosure of Interests both fit on page 12, References begin cleanly on page 13, zero `??` references — verified via pypdf page-by-page text extraction after a clean from-scratch rebuild (no font/margin/spacing tricks; achieved via table-caption and prose trimming). |
| **Author Block** | **PENDING_USER** | Round-4 correction (H4 item 5): SOICT 2026 is **single-blind** (author names/affiliations are expected to appear in the submitted PDF, per `SOICT2026_10DAY_STRENGTHENING_PLAN.md` and `paper.tex`'s own preamble comment) -- the prior wording claiming placeholders were "required for blind review" was backwards. `paper.tex` still carries `Author One`/`Author Two` placeholders only because real author names, affiliations, ORCIDs and any funding/conflict statement have not been provided by the user; this is a pending input, not a venue requirement, and this session does not fabricate or infer them. |

---

## 2. Core Experimental Findings (Round 4 Verified — `results/revision_v4_round4/`)

### E6: PathoROB-Camelyon Masked Evaluation
- **Ground Truth Target ($Q_{\text{uniform}}$, 10 cells, 0.10 each):**
  - Slide-equal within-cell accuracy (Primary Estimand): **0.9110600332**
  - Patch-weighted within-cell accuracy (Sensitivity Estimand): **0.9110600332**
- **Linear Probe on ImageNet ResNet-50:** Validation accuracy **0.961007**.
- **Available-Case Pooled Accuracy:** Consistently overestimates target truth ($0.9461$ to $0.9936$) due to center-label sample size imbalance.
- **Restricted-Target Drift:** Renormalizing over observed cells evaluates a shifted estimand, drifting from $0.8451$ (5 missing cells) to $0.9936$ ($+0.0825$ error under mixed subsampling).
- **Mixed Subsampling Envelope:** With 2 missing cells and 1 slide revealed per remaining cell, finite-reference uncertainty via the round-4-fixed engine (H1) yields $[0.3218, 0.9984]$ (width $0.6767$), strictly containing target truth $0.9111$ — matches the reviewer-supplied reference to full float precision.
- **Frozen Site-Only Baseline:** Pre-fit on training majority labels per site. Standardized accuracy under uniform $Q$ is mathematically and empirically **0.5000** (pooled: $0.5131$).
- **CABV Predictor-Aware Envelope:** Correctly encloses the true reference accuracy across all evaluated masks ($M_Q \in [0.10, 0.50]$ plus mixed subsampling).
- **Round-4 fixes:** `--output-dir`/`--parquet-path`/`--feature-cache`/`--mixed-subsample-seed` CLI args added (previously hardcoded); `slide_provenance_manifest.csv`'s `n_patches` bug fixed (see G2/H4 above); reproduction disclosed as cached-feature (not fresh extraction).

### E7: Finite-Sample Confidence Sets & Calibration

**Round-4 correction:** the numbers previously listed here (S1 width $0.4659$, S6 coverage
$0.9855$, etc.) did NOT match `e7_simulation_calibration.csv`, the actual artifact
`e7_simulation_calibration.py` produces when run today -- confirmed by rerunning the unmodified
script and diffing against the committed CSV (byte-identical, deterministic, reproduced again into
`results/revision_v4_round4/` with an added `--output-dir` flag). The prior numbers were stale
(from an earlier parameterization, e.g. S5's actual probabilities are 0.02/0.98, not the
previously-stated 0.01/0.99) and are corrected below to the values actually in the artifact, per
H4's "every count/metric must come from final artifacts" requirement.

- In simulation with 2,000 independent datasets across 6 regimes (`mean_pop_cs_width` column):
  - **S1 (Full support, $n=15$):** Point coverage $1.0000$ (95% MC CI $[0.9982, 1.0000]$), Width $0.5044$.
  - **S2 (Full support, $n=100$):** Point coverage $1.0000$ (95% MC CI $[0.9982, 1.0000]$), Width $0.2026$.
  - **S3 (1 missing cell, $n=15$):** Point coverage $1.0000$ (95% MC CI $[0.9982, 1.0000]$), Width $0.5586$.
  - **S4 (2 missing cells, $n=15$):** Point coverage $1.0000$ (region coverage $0.9985$, 95% MC CI $[0.9982, 1.0000]$), Width $0.6815$.
  - **S5 (Extreme probabilities $0.02$/$0.98$):** Point coverage $1.0000$ (95% MC CI $[0.9982, 1.0000]$), Width $0.2114$.
  - **S6 (Clustered dependence stress $\rho=0.30$):** Point coverage $0.9930$ (95% MC CI $[0.9883, 0.9962]$), Width $0.2758$.

### E8: Budgeted Data Acquisition
- Decouples *empirical support completion* from *finite reference uncertainty* via the round-4-fixed shared engine (H1).
- Evaluates both slide-equal primary and patch-weighted sensitivity metrics.
- Across 10 evaluation runs:
  - `missing_cell_prioritized`: Zero missing support mass achieved at budget **2.0 slides** (AUWBC = $0.0270 \pm 0.0024$).
  - `target_weighted` (heuristic): Zero missing support mass achieved at budget **2.0 slides** (AUWBC = $0.0280 \pm 0.0024$).
  - `uniform_cells`: Zero missing support mass achieved at budget **2.1 slides** (AUWBC = $0.0275 \pm 0.0034$). **Round-4 correction:** the round-3 report (`ROUND_3_REVIEW_RESPONSE.md`) stated $0.0287 \pm 0.0024$ here; that was a documentation error, confirmed against the actual `acquisition_summary.csv` artifact (identical in round 3 and round 4).
  - `uniform_groups`: Zero missing support mass achieved at budget **2.3 slides** (AUWBC = $0.0305 \pm 0.0035$).
- All four policies' primary (slide-equal) and sensitivity (patch-weighted) columns are numerically identical for this dataset — verified via a synthetic 10-vs-100-patch counter-test that the engine correctly differentiates when slide sizes genuinely differ, confirming this is a real data coincidence (the 2 initially-missing cells have uniform per-slide patch counts), not an engine bug.
- Non-achieved runs preserve `censored=True` without artificial limit imputation. Pool exhaustion does not inflate budget spent.
- **Round-4 fix:** `protocol_frozen.json` is now written BEFORE the acquisition-policy loop runs (captures `git_commit` + UTC timestamp), not retrospectively after the run completed; carries an explicit `retrospective_amendment_note` disclosing round 3's post-hoc equivalent.

---

## 3. Disclosed Limitations & Boundary Conditions

1. **CAMELYON16 Biological Patient Identity:** 68 slides lack primary-source patient identifiers. Zero leakage is guaranteed across derived grouping keys; biological patient leakage is explicitly disclosed as `NOT_ASSESSED`.
2. **E8 Heuristic Characterization:** `target_weighted` incorporates randomized tie-breaking and is reported as a heuristic without claims of theoretical optimality or uniform superiority over `missing_cell_prioritized`.
3. **Finite-Reference vs. Population Coverage:** Mixed-subsampling bounds are finite-reference deterministic envelopes over unrevealed items in the fixed collection, distinct from population Bernoulli confidence sets.
