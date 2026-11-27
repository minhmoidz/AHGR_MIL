# SOICT 2026 CABV revision — STATUS

**For the current state of the submission, read `revision_v3/CURRENT_STATUS.md` first.** This
file is the round-by-round narrative log; sections below are kept in chronological order
(newest first) for audit purposes.

## ROUND 5 (2026-09-06) — see `CURRENT_STATUS.md` for the full current-state summary

Closed this round: Disclosure moved to page 12 (all content outside References now fits in 12
pages); R12 (HIER/IER model provenance) closed via a read-only audit, no retraining, with two
disclosed gaps (UNI2-h encoder hash unknown, `IMM.py` source-hash mismatch); R13 confirmed
DEFERRED (its script is not part of the evidence chain); R14 closed (PathoROB's `patient_id`
placeholder is now defended with an assertion and an explicit NOT_ASSESSED note, matched in
`paper.tex`); Table 3's caption/prose no longer implies a population interval is necessarily
wider than the plug-in envelope; the CABV default-target description was corrected to match
`bounds_engine.py::q_uniform`'s actual Cartesian-product-including-unobserved-cells behavior, and
D0/D1 domain-resolution shorthand is now defined at first use. `issue_tracker.csv` gained a
`provenance_note` column and a new safe read-modify-write helper
(`revision_v3/safe_tracker_update.py`) after an earlier truncation incident (full account in
`IMPLEMENTATION_REPORT.md`'s "ROUND 4b" section). Full suite: **89/89 pass**.

## ROUND 4b (2026-09-06, same day) — submission-candidate pass

Body trimmed from 15 to **12 pages** (pages 1-12 of the compiled PDF are Introduction through
Conclusion; page 13 opens with the one-line mandatory "Disclosure of Interests" boilerplate
immediately followed by the reference list) via real prose cuts only — no font/margin/spacing
changes. Three semantic bugs found and fixed: (1) `paper.tex` §4 named only schema `cabv-2.0` and
claimed CABV "never reads model outputs" without qualification, when the actual CLI has a second
`cabv-3.0` envelope with an optional, already-implemented model-dependent `prediction_evaluation`
stage — now described correctly as two separate stages; (2) a stale hardcoded `Prop.~2` LaTeX
citation inside `build_tables.py`'s table generator, from before the theorem section was
consolidated into one `Proposition 1` + renumbered corollaries — replaced with a real
`\ref{prop:site-only}` so it can never drift out of sync again; (3) an "assumption-free" overclaim
about Corollary 3's generic envelope, which Sect. 3 itself says requires an achievable-range
assumption — corrected. Table 1 was rebuilt to read the corrected E5.1 artifact directly as the
paper's primary simulation result, with the original 4,500-configuration sweep demoted to
`manuscript/tables/legacy/` (artifact only). Two real citations (Imbens & Manski 2004; Polo et al.
2024, NeurIPS) were verified via web search and added to `references.bib` before use.

**All three external fetch scripts were actually executed end-to-end this pass** (DANTA-MIL,
PathoROB, and the corrected Patho-Bench network audit `e52_pathobench_audit.py`), each
reproducing the exact numbers already cited in the paper — closing the round-4 residual that had
only verified commit-reachability, not a full run. `run_pipeline_v3.sh` gained an explicit
`simulation` stage (previously E5.1/E5.2 were not named in the runner at all), a
`--full-out-dir`/local-input SHA-256 hash manifest for full-mode reproducibility, and a real
value-asserting `tables` smoke check (previously a bare module import).

**A self-inflicted incident, disclosed in full:** a Python read-modify-write script bug truncated
`issue_tracker.csv` to its header row, destroying all 23 rows of R01-R23 history (the file was
untracked by git, so it could not be recovered from version control). It was reconstructed from
the master plan's original R01-R23 definitions plus `IMPLEMENTATION_REPORT.md`/`STATUS.md`'s own
narrative, verified via a round-trip read-back. See `IMPLEMENTATION_REPORT.md`'s "ROUND 4b" section
for the full account. Full test suite: **86/86 pass** (unaffected by the CSV incident).

## ROUND 4 (2026-09-06) — see IMPLEMENTATION_REPORT.md's ROUND 4 section for detail

A further review of the round-3 "FIXED" `check_registry_prediction_consistency` found it still
crashed on any real multi-slide registry (`.set_index` used the non-deduplicated column against
the deduplicated frame), silently accepted two patients with swapped domains (only an aggregate
domain-vocabulary check, not a per-patient one), and that the CLI's CSV loaders silently coerced
zero-padded codes like `"05"` to the integer `5`. **All three fixed this round, each reproduced
before fixing and each covered by a new counterexample test** (86/86 full suite passing, up from
81/81). Uncertainty reporting was tightened further: both the Type-I inflation (0.066 vs. nominal
0.05) AND the interval's own coverage shortfall (0.933 vs. nominal 0.95) are now stated together,
all resampling intervals are labeled "exploratory percentile-bootstrap intervals" (never
"confidence intervals"), and the null-simulation's null is explicitly described as one synthetic
generator's own marginal associational null, not a causal null. The E5.1 Monte Carlo SE fix
(seed-first aggregation; 0.62 mean pairwise correlation measured across grid cells sharing a
seed) from round 3 was folded into the main paper narrative this round. The full manuscript and
`claim_evidence_matrix.md` were rewritten end-to-end for consistency across every artifact
produced in rounds 1-4 (old Holm/significance claims, old bounds, the "0/95 CABV-ready" claim,
the small-site-confound dismissal, and the Brier/NLL calibration-vs-discrimination claim all
removed; domain-resolution findings, the E5.1 final simulation, and the registry-omega-vs-OOF-
envelope-width distinction added to the main narrative). W7 is done: `fetch_pathobench_readiness.sh`
and `fetch_pathorob_metadata.sh` now pin and verify the exact commit cited in `paper.tex`;
`fetch_danta_splits.sh` is new (URL/commit taken verbatim from `references.bib`, not guessed —
an initial draft used a placeholder URL and was caught and corrected before use); all three
commits were verified reachable via lightweight `git ls-remote`/HF-API calls this session;
`run_pipeline_v3.sh --mode smoke|full --stage all` replaces the flat `run_pipeline.sh` and was
actually executed in smoke mode this session (exit 0), including a genuine CLI-subprocess →
JSON-artifact end-to-end check.

**Honest residual: the manuscript is NOT within the 12-page budget.** Body is 15 pages (down
from 16 at the start of this round via real, content-preserving cuts), references are 2 pages,
17 pages total. Further cuts were not made because the remaining content is either explicitly
protected (theorem conditions, CABV contract, inference limitations) or is itself new required
content (domain-resolution and E5.1 subsections). PDF was verified by extracting its actual text
(not just grepping `.tex` source): 0 occurrences of stale numbers/claims (`0.436`, `94.3%`, `94%`,
`Holm-corrected`, `earlier draft`, `earlier pass`, `nuisance subspace`), 0 unresolved `??` refs.
Author block remains a placeholder, blocked on the user, not on any technical item.

Outstanding after round 4: the page-budget shortfall above; author names/affiliations/funding;
the three fetch scripts' full `git clone` step was not executed end-to-end this session (only
commit-existence verified); CPTAC/PANDA/BRACS Patho-Bench candidates remain unverified (same as
end of round 3). See `IMPLEMENTATION_REPORT.md`'s ROUND 4 section for the full per-item
engine/integration/manuscript sync table.

## ROUND 3 (2026-09-06) — see IMPLEMENTATION_REPORT.md's ROUND 3 section for detail

A second independent review of the Round-2 artifacts found: a silent bootstrap-denominator bug
(missing-stratum draws averaged over a shrunken stratum set without being counted), an
unvalidated significance claim (no null-calibration check had been run), a CLI circularity bug
(SITE_ONLY fit its lookup from the very evaluation labels it was scoring), a metadata certificate
that computed its status from its own internal default target regardless of `--target`, Table 4
still reading the pre-revision inference pipeline, and methodological issues in the E5.1 pilot
(point/envelope/midpoint conflated, "coverage" used for a non-statistical containment property,
Monte Carlo SE computed at the wrong replicate unit). **All fixed this round, each with a new
counterexample test — not just a reproduction of an existing number.** Full test suite: 81/81
pass. Key finding from the null-calibration check: the domain-cluster bootstrap's p-value is
**not validated** (empirical Type-I rate 0.066 vs. nominal 0.05, +32% relative, n=4000 null
datasets) — consequently **no p-value or Holm-adjusted p-value is reported anywhere in the
manuscript any more**, for any outcome. E5.1 was rerun at n_seeds=50 under a frozen final config
and the positive-control finding holds up tightly. E5.2 (Patho-Bench) got real network access
this round (curl was broken, not the network) and audited all 95 tasks' actual files — result: 0
verified explicit/derivable provenance, 47 unverified candidates, 48 unresolved (a real, honest
number, not padded to the plan's target).

Still not done: full `claim-evidence-matrix.md` rewrite (5 more rows patched this round: E4, E5,
E7, E11, E12; not a full pass), the 12-page trim, and the W7 reproduction runner.



Updated 2026-09-05, second pass (post-reviewer-feedback). See `revision_v3/issue_tracker.csv`
(now with engine_level / integration_level / manuscript_level columns, as the reviewer required)
and `revision_v3/IMPLEMENTATION_REPORT.md` for the full reviewer-facing report.

## Overall verdict: NEEDS_FIX — Critical gate NOT yet PASS

**Do not treat the Critical issues (R01-R05) as closed for accept/submit purposes.** They are
FIXED at the engine level and (for R01-R04) at the manuscript level, verified by tests and by
recompiling the PDF, but the reviewer's own standard ("Không đánh dấu Critical gate PASS cho đến
khi theory, code, tables và PDF nhất quán") requires ongoing vigilance: this pass found and fixed
THREE distinct places where a prior "FIXED" claim was not actually fixed end-to-end (the
manuscript table file, the pushforward computation, and the theorem's own proof text). A third
independent check before submission is warranted.

## What changed this pass (round 2, in response to explicit reviewer findings)

1. **R02 table gap closed**: `manuscript/tables/tab_consequence.tex` was still showing the
   pre-revision `[0.436, 0.936]` TSS-only interval — the round-1 fix only touched a side-channel
   `revision_v3/` script, not `build_tables.py` (the actual generator feeding the PDF).
   `build_tables.py` now imports `bounds_engine` directly; regenerated table verified clean
   (`grep` for `0.436` / `94.3\%` / `94\%` across `manuscript/` returns only one explicitly
   `SUPERSEDED`-labeled row in `claim_evidence_matrix.md`, corrected in place).
2. **R04 pushforward bug fixed**: `pushforward_omega_d0_to_d1` only ever pushed forward *observed*
   D0 cells, so it always returned 0 regardless of the actual TSS→source-name map. Fixed in
   `bounds_engine.pushforward_target` (uses the full D0 target grid); verified against an
   independently-computed reviewer reference to full float precision (lung 0.10294117647058824,
   kidney 0.37575757575757557). Two new counterexample tests show coarsening does not always
   resolve missing cells.
3. **R01/R03 theorem fixed (round 2)**: the round-1 proof still wrote `R_Q(f) = sum Q(s,y) hat
   r_f(s,y)` — conflating the population estimand with a finite-sample plug-in estimator — and
   required the missing-cell loss to reach *exactly* 0 and 1 (stronger than necessary; a bounded
   loss varying between 0.2 and 0.8 already breaks identification). `theory.md` v4 and
   `paper.tex` Sect. 3 now state sufficiency purely in terms of the population law, introduce the
   achievable-range `A_{f,l}(s,y)` for the necessity direction, and separate the plug-in estimator
   into its own explicitly-labeled remark.
4. **W3 (CLI) done this pass**: `cabv_cli.py` v3 adds `--target`/`--predictions`/
   `--predictor-type`/`--default-label`, produces two separate output objects (metadata
   certificate always; prediction evaluation only if `--predictions` given), validates inputs via
   `bounds_engine` (rejects negative/NaN weights, weights not summing to 1, out-of-range
   accuracy, reversed intervals, inconsistent predictor declarations). 11 new integration tests.
5. **W4 (inference) done for the accuracy outcome**: `inference_engine.py` implements one
   estimand (fold×label-standardized gap) and one resampling procedure (domain-cluster bootstrap,
   keeping a TSS code's records together across every fold) feeding BOTH the CI and a two-sided
   bootstrap p-value — replacing the pre-revision mismatch (patient-weighted estimate/CI vs.
   site-weighted p-value). Applied identically to MIL-A, MIL-B and mean-logistic. Real numbers:
   standardized gaps 0.133/0.134/0.158, domain-cluster 95% CIs [0.018,0.272]/[0.018,0.254]/
   [0.010,0.263], bootstrap p=0.024/0.024/0.038 — wider, more conservative than the pre-revision
   site-permutation p<0.001, all three still excluding 0. **Brier/NLL/Confidence outcomes are NOT
   re-derived this way — open gap, stated as such.**
6. **R05 resolved, not just labeled**: `bounds_engine.fixed_collection_accuracy_bounds`
   implements the plan's preferred fixed-collection-with-published-weights OOF construction.
   MIL-A/MIL-B/mean-logistic bounds in the paper now use this (wider: width 0.628 vs. the
   pooled fallback's 0.500), and the "contains the site-only value" claim is verified against it,
   not against the narrower pooled number.
7. **Entity-type correction**: International Genomics Consortium (nonprofit) was wrongly lumped
   into a "commercial vendor" bucket with Indivumed/Cureline/ILSBio/Asterand (genuinely
   commercial). Split into `COMMERCIAL_BIOSPECIMEN_VENDOR` (11 codes) and
   `NONPROFIT_RESEARCH_CONSORTIUM` (5 codes); `source_mapping.csv`/`source_mapping_review.md`
   corrected; mapping-build script moved from a scratch directory into `revision_v3/` so it is
   actually a reproducible, checked-in artifact.
8. **Unit bug found and fixed**: the W1 D1 seen/unseen rerun (and, in reconciling it, a
   pre-existing discrepancy in `table_consequence`'s TSS-only pooled accuracy) were computed at
   SLIDE granularity though the project's primary metric is patient-level. Fixed to report and
   label both units; the qualitative finding (accuracy drops sharply from D0 to D1) survives at
   patient level too.
9. **Manuscript prose**: "an earlier draft of this analysis reported..." narration removed from
   the main prose (case study, conclusion) per reviewer instruction — that history now lives only
   in `IMPLEMENTATION_REPORT.md`. Tables regenerated from the corrected artifacts; PDF recompiled
   (tectonic, 0 errors) and spot-checked against the new prose.

## E5.1 pilot run this pass (P1 core, per reviewer instruction to continue past W3/W4)

`revision_v3/e51_simulation_standardized_estimator.py` (config frozen in `e51_config.json` before
running) adds a direct cell-standardization estimator (via `bounds_engine`) to the existing
pooled-vs-oracle simulation, fixing R20. 10-seed pilot result (`revision_v3/E51_RESULTS.md`):
while support is complete (`rho<=0.5`), the cell-standardized estimator's absolute error vs. the
oracle stays flat around `0.011` while the pooled estimator's grows from `0.012` to `0.150`; at
`rho=1` (matching the real registries' single-label-per-site structure) support fails exactly as
predicted (8/16 cells missing, envelope width `0.500`) and the estimator correctly reports a wide
range instead of a wrong point. **This is a pilot (n=10 seeds), not scaled to a final run this
session, and not yet incorporated into the manuscript.**

E5.2 (Patho-Bench breadth audit) was assessed and **not started this pass**: it requires a local
clone of the Patho-Bench repository (33 datasets), which is not present in this environment, and a
network clone plus a genuine schema/value-level audit (not the allowlist+head(5) shortcut R11
flags) was judged too large to timebox safely alongside everything else in this session. This is a
practical scoping decision, not a claimed blocker beyond that.

## Honest residuals from this pass

- **Page budget got worse, not better (by design/instruction)**: body is now 15 pages (was 14
  after pass 1, was presumably ~13 pre-revision per the plan's own R21 finding). The reviewer
  explicitly said not to trim until content is stable — it still isn't (W4 Brier/NLL, W5, full W6
  remain). This is flagged, not hidden.
- Table 4's Brier/NLL/Confidence rows still carry the R06 estimand-mismatch defect; only the
  accuracy row is fixed.
- `claim_evidence_matrix.md` had two directly-contradicted rows (E16, E17) patched in place as
  `SUPERSEDED`; the matrix has NOT had a full W6 rewrite.
- W3's negative-test coverage is unit-level (bounds_engine, identifiability_certificate) plus a
  handful of CLI-level smoke tests; the plan's full negative-test matrix (multislide patients,
  empty restricted target, unknown domains, row/duplicate-slide invariance, etc.) is not yet
  exercised end-to-end through the CLI.
- E5.1/E5.2/E5.4/E5.5 (new P1/P2 experiments) were **not reached this pass either** — all
  remaining time went to closing the reviewer's explicit Critical/Major findings and W3/W4, per
  their stated priority order. This is the next work if continued.
- R06/R07/R08/R09/R10/R15/R19 are marked FIXED; R11-R14, R16-R18, R20, R22 remain fully OPEN,
  unchanged from pass 1 (not reached, not claimed otherwise).

## Full test suite

```
python3 -m pytest soict_siteconfound/ -q
# 69 passed
```
(21 original `test_siteconfound.py` tests, unaffected by this pass, + 30 in `test_bounds_engine.py`
+ 7 in `test_inference_engine.py` + 11 in `test_cabv_cli.py` = 69.)
