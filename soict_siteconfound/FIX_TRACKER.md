# FIX_TRACKER — Phase 1 (correctness & reproducibility)

Scope: fix correctness and reproducibility of `soict_siteconfound/manuscript/paper.tex`
and its supporting code/artifacts. **No research extension in this phase.**

Venue: SoICT 2026 (https://soict.org/submission/paper-submission/), verified 2026-09-12:
- **12 pages maximum, excluding references**
- Springer **CCIS** template (LNCS/CCIS format rules)
- **Single-blind** — author names and affiliations must be *included*
- PDF, **no page numbers**

---

## Scope lock: source of truth

| Item | Decision |
|---|---|
| Built source | `manuscript/paper.tex` (inputs `abstract_revised.tex`, `theory_revised.tex`) |
| Compiler | `/opt/anaconda3/bin/tectonic` (verified present) |
| Auto-generated tables | `manuscript/tables/*.tex` via `build_tables.py` and `revision_v5/build_paper_tables_v5.py` — **never hand-edit** |
| Camelyon ResNet-50 artifact | `results/revision_v4_round4/external_predictions.parquet` (5459 rows, 28 slides) |
| Camelyon Phikon artifact | `results/revision_v5/w2_phikon/final_verified/external_predictions.parquet` (5459 rows, 28 slides) |
| **Superseded** | `results/revision_v4/external_predictions.parquet` (5528 rows, **25 slides** — a different split; must not be paired with v5) |

`revision_v4_round2/3/4` carry byte-identical predictions (pooled acc 0.947793, same hash
`2b451907f756`); round4 is canonical because it is the round that carries the `patient_id`
column and the frozen manifest matching the v5 Phikon split.

## Estimand and protocol as they stand BEFORE any change

- **Target estimand.** $\Delta_Q(A,B) = \mathrm{Acc}_Q(A) - \mathrm{Acc}_Q(B)$ over a declared
  cell universe $\mathcal T = \mathcal S \times \mathcal Y$ with a label-uniform target $Q$.
  - TCGA-Lung: $\mathcal S$ = 68 raw TSS codes, $\mathcal Y=\{0,1\}$ → 136 cells, $Q(c)=1/136$.
  - Camelyon: $\mathcal S$ = 5 centres, $\mathcal Y=\{0,1\}$ → 10 cells, $Q(c)=1/10$.
- **Protocol, TCGA-Lung.** 5-fold patient-disjoint CV; MIL-A/MIL-B/Mean-Logistic scored
  out-of-fold (OOF). The TSS-only baseline is **not** OOF in `run_pilot_study.py` (see F2).
- **Protocol, Camelyon.** One frozen train/val/reference split (11,224/5,719/5,459 patches);
  both encoders frozen, linear head fit on train only; reference split used for evaluation.
- **Reported quantity.** Plug-in finite-collection envelope
  $[\bar\Delta_{\mathcal O}-\omega,\ \bar\Delta_{\mathcal O}+\omega]$, $\omega=\sum_{c\notin\mathcal O}Q(c)$.
  This is a **missing-support** envelope, **not** a confidence interval — no sampling
  uncertainty is represented in it.

---

## Findings

Status legend: `OPEN` → `FIXED` → `VERIFIED` (re-run + test) | `WONTFIX(reason)`

### F1 — Camelyon pairing joins on a non-unique key and pairs mismatched slides
- **Where:** `pairwise_bounds_engine.py::compute_paired_differences`;
  `run_pilot_study.py::run_pathorob_camelyon_pilot`
- **Verification (reproduced):** `patch_id` is not unique (5236 unique / 5459 rows). The engine
  calls `drop_duplicates(subset=[id_col])`, silently discarding rows, then inner-joins.
  Pilot pairs = **1207**, of which **427 pair different slides** and **211 pair different
  labels**. The pilot also pairs the *superseded* `revision_v4` ResNet artifact (25 slides,
  5528 rows) against the v5 Phikon artifact (28 slides, 5459 rows).
- **Fix:** join on `(slide_id, patch_id)`; fail closed on duplicate keys; assert label/centre
  agreement across models; report unmatched counts. Repoint to `revision_v4_round4`.
- **Consequence:** correct pairing yields **5459** pairs, 0 label mismatches, 0 centre
  mismatches. Uniform-target difference = **+0.053373**, not the published **+0.212**.
- **Corroboration:** the paper's own `tables/tab_v5_encoders.tex` (Phikon uniform-$Q$ 0.964
  vs ResNet-50 0.911) already implies +0.053 — the prose contradicted the paper's own table.
- **Test:** `test_pairwise_bounds.py::test_duplicate_key_fails_closed`,
  `::test_metadata_mismatch_fails_closed`, `::test_composite_key_pairs_all_units`
- **Status:** FIXED → VERIFIED

### F2 — TSS-only "OOF baseline" is a registry-wide oracle that reads test labels
- **Where:** `run_pilot_study.py::run_tcga_lung_pilot` lines ~42–44
- **Verification (reproduced):** all **68/68** TSS codes are label-pure, so the registry-wide
  majority lookup scores **1.000**, not 0.883. That lookup is fit on the full registry
  including the patients it is scored on. The MIL models it is compared against are OOF.
- **Consequence:** the pilot's dominance graph compares an oracle to OOF models
  (naive pooled diff MIL-A − TSS-Only = **−0.094**), while the paper's prose quotes
  **+2.3%** from `tab_consequence.tex`, which uses the *correct* train-fold-only lookup
  (0.883). The paper's two statements describe opposite orderings.
- **Fix:** make the pilot baseline **train-fold-only OOF** (fit per fold on training patients,
  fallback = training-majority label, no test labels). Retain the registry-wide variant only
  under the explicit name `TSS-Only (oracle diagnostic)`, excluded from the OOF comparison.
- **Test:** `test_pairwise_bounds.py::test_oof_lookup_never_sees_test_labels`
- **Status:** FIXED → VERIFIED

### F3 — Theory overclaims sharpness and conflates sample means with population quantities
- **Where:** `manuscript/theory_revised.tex`, Theorem `thm:pairwise`
- **Issues:** (a) $\bar D_c$ is a sample cell mean written as if it were
  $\mathbb E[D\mid c]$; (b) the envelope is a missing-support range, not a confidence
  interval; (c) claimed "sharp" for *every* fixed pair, but if $A\equiv B$ then
  $\Delta_Q=0$ identically and $[-\omega,+\omega]$ is not sharp; (d) sharpness needs
  achievable ranges + variation independence across missing cells; (e) the pairing
  variance-reduction claim holds only when $\mathrm{Cov}_c(A,B)>0$.
- **Fix:** restate as a plug-in **outer** envelope; give sharpness as a separate result with
  explicit conditions; condition the variance claim; add the site-only exact corollary.
- **Status:** FIXED → VERIFIED

### F4 — Simulation: code/paper mismatch and a false "eliminates false superiority" claim
- **Where:** `run_extended_experiments.py::run_simulation_grid`; `paper.tex` §5.1; abstract
- **Verification (reproduced from `results/extended_experiments_results.json`):**
  - SA false-superiority rate is **0.50** at $\rho=0$ and **0.22** at $\rho=0.2$ — not 0%.
  - Standardized baseline has **identical** FSR to SA at every $\rho$ in this sweep.
  - SA resolution rate is **1.00** at all six $\rho$ (it never abstains), so the abstract's
    "safely abstains" story is unsupported by this sweep.
  - Code uses `margin=0.0`; paper claims $\delta=0.01$.
  - Oracle is `generate(rng, 8, 500)` = **4,000** observations; paper says **16,000**.
- **Fix:** run the declared protocol ($\delta=0.01$, sizes stated), report pooled /
  standardized / support-aware on one protocol, define FSR and regret explicitly, and
  report the abstention convention rather than crediting abstention with zero regret.
- **Status:** FIXED → VERIFIED

### F5 — Coarsening experiment is not reproducible (`hash()` is salted per process)
- **Where:** `run_extended_experiments.py::run_coarsening_experiment`
- **Verification:** `f"grp_{hash(s) % 14}"` uses Python's string hash, randomized per process
  unless `PYTHONHASHSEED` is fixed. Two runs give different D1 groupings, so the reported
  D1 width is not reproducible; it is also a *synthetic* grouping presented beside a real
  documented-institution mapping.
- **Fix:** replace with the documented GDC source-site mapping actually used by the
  resolution audit; if a synthetic control is wanted, derive it from a stable digest.
- **Status:** FIXED → VERIFIED

### F6 — Resolution audit: "newly supported" mass misreads the audit column
- **Where:** `paper.tex` §6.1 ("only $0.103$/$0.376$ of mass becomes newly supported")
- **Verification:** in `results/revision_v3/domain_resolution_audit.csv`,
  `pushforward_omega_from_D0_uniform_target` = 0.1029 (lung) / 0.3758 (kidney) is the
  **residual missing mass after** the pushforward. Newly supported mass is
  $0.500-0.103=\mathbf{0.397}$ (lung) and $0.667-0.376=\mathbf{0.291}$ (kidney).
- **Fix:** report residual $\omega$ and newly-supported mass as distinct quantities.
- **Status:** FIXED → VERIFIED

### F7 — Undefined cross-references render as "??" in the PDF
- **Where:** `paper.tex` references `prop:site-only` (4×) and `sec:limitations` (2×);
  neither label is defined anywhere. Confirmed in `paper.log`: "undefined references".
- **Fix:** define `prop:site-only` on the new site-only corollary in `theory_revised.tex`;
  point `sec:limitations` at the existing `sec:reporting` label.
- **Status:** FIXED → VERIFIED

### F8 — Conclusion exceeds the 12-page content limit
- **Where:** compiled `manuscript/paper.pdf`
- **Verification:** 15 pages total. Page 12 holds only the heading "9 Conclusion" plus two
  lines; the remaining conclusion text **and** the Disclosure of Interests sit on page 13,
  alongside the start of References. SoICT allows 12 pages *excluding references*, so
  content on page 13 is over the limit. Checking that the word "Conclusion" appears on
  page 12 is not a sufficient test.
- **Fix:** tighten prose so all content ends by page 12; verify by extracting the PDF text
  and asserting the last content page index.
- **Result:** 15 pages total; §9 Conclusion *and* the Disclosure of Interests now close on
  page 12 and page 13 begins with `References`. Material removed to get there, none of it
  deleted from the repository: Table 4 (`tab_inference`, exploratory intervals whose
  null-calibration failed nominal) and the AUWBC per-condition tabular (`tab_v5_audit`) are
  now cited as generated artifacts instead of being printed; the overview figure and the
  per-fold audit table remain in `\iffalse` blocks.
- **Test:** `test_paper_pdf_compliance.py::test_content_ends_within_page_limit`,
  `::test_conclusion_and_disclosure_are_inside_the_limit`
- **Status:** FIXED → VERIFIED

### F9 — Abstract/contributions/conclusion assert claims the evidence does not support
- **Where:** `abstract_revised.tex`; `paper.tex` §1 contributions, §9 conclusion
- **Issues:** "eliminate false superiority (0.0%)" (contradicted by the paper's own Table 1,
  which prints SA FSR 50%/22%); "$22{,}402$ patches" used as the *evaluation* size when
  evaluation uses the 5,459-patch reference split; "decisively resolves foundation model
  superiority (100% resolution)"; "equivalence-margin decision rule" describes a
  superiority margin, not an equivalence test.
- **Fix:** rewrite to the evidence that survives F1–F6.
- **Test:** `test_paper_headline_numbers_match_pilot_artifact` pins the Camelyon numbers the
  abstract quotes; the remaining claims are prose and were checked by reading them against
  the artifacts, not by an automated test.
- **Status:** FIXED — verified by artifact re-read (partial test coverage)

### F10 — Camelyon slide/patient grouping caveat
- **Where:** `paper.tex` §8
- **Verification:** 68-slide two-centre positive control is nested inside the 97-slide
  collection (+29 Camelyon17 slides from CWZ/LPON/RST). Verified patient grouping exists
  only for Camelyon17; Camelyon16 biological identity is unassessed. The evaluation
  (reference) split itself contains 28 slides / 5,459 patches.
- **Fix:** keep the caveat, state the 28-slide evaluation split explicitly, and do **not**
  convert "unverified" into "absent".
- **Test:** none (prose caveat). Verified by re-reading §8 against the artifacts.
- **Status:** FIXED — no automated test possible

### F11 — UNI2-h checkpoint identity cannot be independently verified
- **Where:** `paper.tex` §7 (case study preamble); `results/revision_v3/MODEL_CARDS.md`
- **Verification:** the cited reference (`chen2024uni`) documents the UNI family, not the
  later UNI2-h checkpoint; the encoder weights are not present locally, so the recorded
  feature identity cannot be hash-verified against a released artifact.
- **Fix:** state this in the paper rather than either dropping the encoder or asserting a
  provenance we cannot check. "Cannot be verified" is reported as such, not as "wrong" and
  not as "verified".
- **Test:** none possible without the weights.
- **Status:** UNRESOLVED — recorded, disclosed in the manuscript

### F12 — Patho-Bench acquisition metadata readiness
- **Where:** `paper.tex` §6.2
- **Verification:** across all 95 Patho-Bench task splits, **0** carry an explicit
  acquisition-centre or scanner column; 47 have a joinable but unverified candidate column
  and 48 are unresolved. Re-checked against `test_audit_pathorob_metadata.py`.
- **Fix:** report the three-way split (explicit / joinable-unverified / unresolved) instead
  of collapsing it to "no site metadata exists".
- **Test:** `test_audit_pathorob_metadata.py`
- **Status:** FIXED → VERIFIED

### F13 — Acquisition-policy ties reported as strict wins
- **Where:** `paper.tex` §8 (AUWBC paragraph); `results/revision_v6/e8_policy_tie_summary.json`
- **Verification:** `missing_first_minimum_conditions = 16` but
  `missing_first_unique_minimum_conditions = 12` and `tied_conditions = 4` (tolerance
  1e-12). A blanket "missing-first is best in all 16 conditions" reads a tie as a win.
- **Fix:** state "tied in the 4 single-cell conditions, strictly lowest in the 12 multi-cell
  ones", and label the comparison a descriptive fixed-design check, not inference.
- **Test:** `test_e8_tie_audit_does_not_turn_ties_into_strict_wins`
- **Status:** FIXED → VERIFIED

### F14 — Risk / accuracy sign conventions
- **Where:** `theory_revised.tex` (definition of $R_Q$); `pairwise_bounds_engine.py`
- **Verification:** the estimand is written as a risk $R_Q$ under a loss $\ell\in[0,1]$,
  while every reported quantity is an accuracy. Mixing the two silently flips the sign of
  every bound endpoint.
- **Fix:** the theory now states that $1-R_Q$ is used *only* when $R_Q$ carries the
  corresponding error loss, and records that the implementation works directly with cell
  accuracies and never mixes conventions.
- **Test:** `test_pairwise_bounds_zero_missing_mass`, `test_compute_pairwise_bounds_partial_support`
  (endpoint orientation)
- **Status:** FIXED → VERIFIED

---

## Unresolved at the end of Phase 1 (recorded, not hidden)

| # | Item | Why it is unresolved |
|---|---|---|
| U1 | UNI2-h checkpoint provenance (F11) | Encoder weights are absent locally; the cited paper covers the UNI family, not UNI2-h. No hash can be computed, so the manuscript declares the identity unverified. |
| U2 | Camelyon16 patient grouping | The PathoROB release exposes no patient identifier for Camelyon16. Patch-level pairing within a slide is therefore **not** demonstrably patient-disjoint. Reported as *unassessed*, which is not the same as *absent*. |
| U3 | Within-cell sampling error for the five-fold OOF envelope | The Clopper–Pearson–Bonferroni module assumes one fixed predictor per cell; a TSS whose patients straddle folds violates that. No coverage statement is attached to the $[0.338, 0.965]$ envelope. |
| U4 | Cluster-bootstrap intervals for the seen/unseen gap | Null-simulation calibration failed nominal ($\alpha=0.05$ rejection rate 0.066, coverage 0.933). The intervals are retained as exploratory output only and carry no $p$-value. |
| U5 | Whether support-awareness beats standardization in a *complete-support* design | It cannot: at $\omega\approx0$ the two rules are identical by construction. Demonstrating a separation requires a simulation with genuine missing cells, which is Phase-2 work and was deliberately not run here. |
| U6 | Empirical correctness upstream of the prediction artifacts | The regression tests constrain the bounds engine and the manuscript's numbers against the stored artifacts. They cannot certify the training/inference code that produced those artifacts. |

---

## Regression tests added

`test_pairwise_bounds.py` (extended) and `test_paper_pdf_compliance.py`:

| Test | Guards |
|---|---|
| `test_duplicate_key_fails_closed` | F1 — non-unique join key raises instead of dropping rows |
| `test_composite_key_pairs_all_units` | F1 — multi-column key pairs every unit |
| `test_metadata_mismatch_fails_closed` | F1 — disagreeing label/cell across models raises |
| `test_unmatched_records_are_not_silent` | F1 — unmatched counts surfaced, not silent |
| `test_target_weights_must_be_valid` | target $Q$ normalization / negative mass |
| `test_support_universe_counts_target_cells_not_observed_cells` | $\omega$ counts target cells, not observed cells |
| `test_site_only_lookup_exact_value_under_uniform_labels` | F2 — exact site-only value, no interval |
| `test_fold_aggregation_weights_sum_to_one` | $\sum_k \pi_k \omega_k$ aggregation |
| `test_outer_envelope_is_not_sharp_when_predictors_agree` | F3 — outer vs sharp distinction |
| `test_paper_headline_numbers_match_pilot_artifact` | F1/F9 — headline numbers regenerated from the corrected artifacts |
| `test_simulation_protocol_and_coarsening_are_as_declared` | F4/F5 — declared $\delta$, oracle size, documented-institution coarsening |
| `test_content_ends_within_page_limit` | F8 — no main content past page 12 |
| `test_conclusion_and_disclosure_are_inside_the_limit` | F8 — the *whole* conclusion, not just the word |
| `test_no_undefined_references` | F7 — no `??` survives in the PDF |

`test_revision_v6_audits.py` (pre-existing, re-run):

| Test | Guards |
|---|---|
| `test_oof_fold_audit_reaggregates_slides_and_explains_width` | P2 — per-fold audit reproduces the 0.628 width |
| `test_certificate_names_empirical_scope_not_population_zero` | P5 — registry-absent $\ne$ population structural zero |
| `test_e8_tie_audit_does_not_turn_ties_into_strict_wins` | F13 — acquisition-policy ties stay ties |

**Caveat retained in REPRODUCIBILITY.md:** these unit tests constrain the engine's
contracts; they do **not** by themselves certify that the empirical pipeline upstream of
the prediction artifacts is correct.

---

## Phase 1.1 — closure audit (P11–P19)

An independent review of the Phase-1 output found eight residual problems; fixing them
overflowed the page limit, which became a ninth. All nine are closed. Per-item evidence
(file:line, command, artifact) is in `PHASE1_1_TRACKER.md`; before/after numbers are in
`PHASE1_1_SUMMARY.md`. Where Phase 1.1 disagrees with the Phase-1 findings above,
**Phase 1.1 is authoritative** and the older text is retained for auditability.

| # | Finding | Fix | Guard | Status |
|---|---|---|---|---|
| P11 | Pairwise audit used a pooled estimand ($\omega=0.500$) beside a fold-specific definition ($\omega=0.627938$) | `fold_aggregated_pairwise_bounds` in `pairwise_bounds_engine.py:247`, wired into the dominance graph at `:463`; §7.1 reports the fold-aggregated $\Delta=\sum_k\pi_k\Delta_{Q,k}(A_k,B_k)$ | `test_fold_aggregated_bounds_combine_per_fold_envelopes`, `test_pairwise_fold_audit_artifact_is_self_consistent`, `test_all_four_graph_entrants_share_one_evaluation_registry` | Closed |
| P12 | False converse: missing support asserted to imply non-identification | Restated as **necessary but not sufficient**, with a two-cell $(0,1)$/$(1,0)$ cancellation counterexample (`theory_revised.tex:39,49`) | `test_per_cell_disagreement_need_not_break_identification` | Closed |
| P13 | "Sharp exactly when $\mathcal S=[-1,1]^m$" overstated | iff stated on $\mathcal S$; joint unrestrictedness demoted to **sufficient**, diagonal $\{t\mathbf 1\}$ given as witness (`theory_revised.tex:104-109`); full proof in `PROOFS.md` | `test_diagonal_achievable_set_already_attains_both_endpoints` | Closed |
| P14 | Prose said the pairwise envelope has width $\omega$ | Width $2\omega$ in abstract, `paper.tex:119,539`, `theory_revised.tex:101` and the engine docstring (engine behaviour was already correct) | `test_pairwise_envelope_width_is_twice_the_missing_mass` | Closed |
| P15 | $4\%$ FSR at $\rho=0$ blamed on oracle Monte-Carlo noise alone | Attributed to a near-tie with **two** error sources (finite oracle SE $0.0048$; evaluation sampling error), with the shared-oracle pairing stated (`paper.tex:262-267`) | — (prose; numbers unchanged) | Closed |
| P16 | `FIX_SUMMARY.md` claimed the residual and newly-supported masses do not sum to $\omega$ | Restated as a partition; artifact confirms lung $0.500000=0.102941+0.397059$, kidney $0.666667=0.375758+0.290909$ | `test_revision_v6_audits.py` + `results/revision_v3/domain_resolution_audit.csv` | Closed |
| P17 | "Certify" used for an envelope with no coverage probability | All 14 remaining occurrences are the artifact noun "certificate"; `paper.tex:530` bounds its meaning to support and estimands | — (prose) | Closed |
| P18 | Scope and Phase-2 gap stated inconsistently | §8 separates three scopes and names the open gap (deliberately missing support, "not run here") (`paper.tex:520-528`) | — (prose) | Closed |
| P19 | Added text pushed main content to page 13 | Editorial compression only (widow-line removal, ~70 rewrites). **Nothing cut**: AUWBC audit, finite-sample calibration check, seen/unseen split, all tables, citations and hedges retained | `test_content_ends_within_page_limit`, `test_conclusion_and_disclosure_are_inside_the_limit` | Closed |

### Phase 1.1 regression tests added (8, all in `test_pairwise_bounds.py`)

| Test | Guards |
|---|---|
| `test_fold_aggregated_bounds_combine_per_fold_envelopes` | P11 — $\sum_k\pi_k$ aggregation of per-fold envelopes |
| `test_fold_aggregated_bounds_require_a_fold_column` | P11 — fails closed without fold information |
| `test_fold_assignment_disagreement_fails_closed` | P11 — models must share one fold assignment |
| `test_pairwise_envelope_width_is_twice_the_missing_mass` | P14 — width $=2\omega$, not $\omega$ |
| `test_diagonal_achievable_set_already_attains_both_endpoints` | P13 — sufficiency, not characterisation |
| `test_per_cell_disagreement_need_not_break_identification` | P12 — missing support is not sufficient for non-identification |
| `test_pairwise_fold_audit_artifact_is_self_consistent` | P11 — published fold audit matches the engine |
| `test_all_four_graph_entrants_share_one_evaluation_registry` | P11 — 946 patients, identical folds/labels/TSS across all entrants |

### Unresolved items after Phase 1.1

U1–U6 above are **unchanged**. U5 (does support-awareness separate from standardization?) is
exactly what Phase 2A would test and is still not run. No Phase-1.1 item was left open.

### State

`pytest soict_siteconfound/` — **150 passed**. `manuscript/paper.pdf` — 15 pages, main
content ends page 12, references 13–15, zero `??`. New artifact: `PROOFS.md`.
`fig:cabv_overview` and `tab:oof-fold-audit` are retained in source but `\iffalse`-d out of
the PDF for space.

**Caveat unchanged at 150 tests:** they constrain the engine, the headline numbers and the
declared protocols; they do not certify the training/inference code upstream of the stored
prediction artifacts.

---

## Post-Phase-1.1 clarifications (P20–P21), recorded while freezing the Phase-2A protocol

| # | Finding | Fix | Guard | Status |
|---|---|---|---|---|
| P20 | Theorem `thm:pairwise`'s iff characterises attainment of the two **endpoints**; calling the result "sharp" invited reading it as "the whole interval is the identified set". $\mathcal S=\{\pm\mathbf 1\}$ attains both endpoints and nothing between | Term changed to **endpoint-sharp** in `theory_revised.tex`, `abstract_revised.tex`, `paper.tex:120`; `PROOFS.md` gains a remark deriving the upgrade condition (connected $\mathcal S$ $\Rightarrow$ the image of the linear functional is an interval; the variation-independent product of Cor. 1 is the convex case) | `test_two_point_achievable_set_attains_endpoints_but_not_interior` | Closed |
| P21 | The support-aware rule is algebraically standardization at an inflated threshold: $\lvert\bar\Delta_{\mathcal O}/(1-\omega)\rvert>(\delta+\omega)/(1-\omega)$. Comparing it to "standardized at $\delta$" therefore compares thresholds, not methods — a claim of advantage on that basis would be unsupported | Identity recorded and verified (200/200 agreement over random observed/missing configurations); Phase-2A is designed around a threshold-matched standardized **curve** rather than a single baseline (`PHASE2A_PROTOCOL.md` §1) | `test_support_aware_equals_standardized_with_an_inflated_threshold` | Closed (design constraint, carried into Phase 2A) |

| P22 | The P20 wording said the identified set is the whole interval "only if $\mathcal S$ is connected". Connectedness is **sufficient, not necessary**: with $Q=(1/2,1/2)$ the disconnected $\{(t,1)\}\cup\{(t,-1)\}$, $t\in[-1,1]$, still has image $[-1,1]$ | Restated as a sufficient condition in `theory_revised.tex`, `PROOFS.md` (with the disjoint-union counterexample) and `PHASE2A_PROTOCOL.md` §9 | `test_connectedness_is_sufficient_not_necessary_for_interval_identification` | Closed |

Suite after P20–P22 and the Phase-2A v2 freeze guards: **183 passed**
(150 after Phase 1.1, +3 theory/algebra guards, +25 protocol freeze guards, +5 oracle guards).
PDF unchanged in compliance: 15 pages, main content ends on page 12, references 13–15.

---

## Phase-2A protocol amendment v2.1 (second author review, 2026-09-13)

Interpretation only. The DGP, the cell set $F$, the seeds, the masks, the target, $\delta$ and the
objectives are unchanged from v2; config `phase2a-missing-support-v2.1`, SHA256
`3d508743bdd2ee7b51924b9a457d8a4fff49873f292916bc6c01a67ed07d6216`
(v2 `2214815b…c495cbc6cf` and v1 `31c1a579…6bc095539` recorded as superseded).

| # | Finding | Fix | Guard | Status |
|---|---|---|---|---|
| P23 | The config claimed the constructed gap was "guaranteed > $\delta$ whenever $\mathrm{acc}_A(c)>0.5$ on $F$". With $Q(F)=0.25$, $\Delta=0.25(2\overline{\mathrm{acc}}_{A,F}-1)$, so clearing $\delta=0.01$ needs $\overline{\mathrm{acc}}_{A,F}>0.52$; and a profiling minimum of $0.0205$ is feasibility evidence, not a guarantee for the analysis seeds | Claim restated as "known exactly per fit through the oracle, NOT assumed to clear $\delta$"; realised per-seed gap reported and never used to filter comparisons; $B$'s implementability from $(x,\text{site})$ alone written down; $F$, hyperparameters and seeds left untouched | `test_constructed_gap_is_known_exactly_but_not_guaranteed_to_clear_delta`, `test_constructed_partner_is_implementable_without_reading_true_labels` | Closed |
| P24 | "A rule that abstains on a gap known to exceed $\delta$ is over-conservative" treats abstention as a defect even when the observed support is compatible with both orderings | Replaced by reporting the **unresolved rate among comparisons whose oracle gap exceeds $\delta$** as a cost in lost decision capacity; avoidable conservatism now requires exhibiting a valid tighter bound under the same information and assumptions | `test_unresolved_on_a_large_true_gap_is_a_cost_not_proof_of_over_conservatism` | Closed |
| P25 | "Non-dominated" was being written as "reaches a point the fixed-threshold family does not" — but a point **on** the frontier is non-dominated too | Four exclusive labels: coincides / non-dominated and distinct / dominated / strict improvement; the unreachability sentence now requires the two stronger labels; H2 no longer asserts the outcome in its statement | `test_non_dominated_is_not_rewritten_as_unreachable_by_the_baseline` | Closed |
| P26 | The pilot was described as "runtime, memory, implementation errors ONLY", but it had already looked at the constructed gap — including a peek at the true gaps on **analysis** seeds 0–19 | `pilot_history` records each event, the numbers seen, the assessment that the peek broke the exploratory/confirmatory separation, and the fact that nothing in the design changed afterwards; profiling scope restated to include feasibility while still forbidding any rule evaluation | `test_profiling_seeds_are_disjoint_and_their_real_scope_is_declared`, `test_pilot_history_records_what_was_seen_including_the_analysis_seed_peek` | Closed |
| P27 | Profiling had no cap of its own, so "separate budget" was unbounded | Profiling capped at 1 CPU-hour, confirmatory at 8, 9 planned in total; unmeasured work recorded as NOT MEASURED rather than estimated into a verified number | `test_profiling_has_its_own_cap_and_the_totals_add_up` | Closed |
| P28 | The hindsight objective was a single string, and the resolution-constrained variant had no rule for the case where no threshold satisfies the constraint | Primary objective = expected regret at $c=0.5$; secondary = minimum margin violation subject to resolution $\ge0.5$, reported **INFEASIBLE/NA** when unsatisfiable and never relaxed; headline is the resolution / margin-violation trade-off with regret alongside, not a scalar | `test_secondary_objective_reports_infeasible_instead_of_relaxing_itself`, `test_headline_is_the_tradeoff_not_a_single_scalar` | Closed |

Suite after the v2.1 amendment: **192 passed** (183 + 9 new freeze guards).

---

## Phase-2A protocol amendment v2.2 (found by the profiling run, 2026-09-13)

One numerical convention, found by running the code rather than by reading it. DGP, cell set $F$,
seeds, masks, target, $\delta$, metrics and objectives unchanged from v2.1; config
`phase2a-missing-support-v2.2`, SHA256 `dcd6f1e28b56a554fad4aa8d1951094b39756c2237627b32bfc2f31337cd0f8a`
(v2.1 `3d508743…d07d6216` also recorded as superseded).

| # | Finding | Fix | Guard | Status |
|---|---|---|---|---|
| P29 | The H1 decision-equality check failed on **30 of 26,064** comparisons in the profiling smoke run. All 30 are exact ties: $\bar\Delta_{\mathcal O}$ landed one ulp above $\delta+\omega$ (envelope decides) while $\bar\Delta_{\mathcal O}/(1-\omega)$ rounded to exactly $t_\omega$ (standardized abstains). All at $n_{\text{per cell}}=25$, where the estimate lattice $1/(16n)$ and $\delta+\omega$ coincide exactly. The identity is sound; v2.1 simply never said what happens *on* the threshold | Tie convention declared in §1 and in `numerical_conventions`: strict inequality for every rule, ties abstain, `tie_tolerance` $=10^{-12}$ applied to the envelope form and the standardized form alike. The tolerance is $10^6$ times below the coarsest lattice spacing $1/(16\cdot400)$, so it fires only on exact ties; ties abstain, so it lowers every rule's resolution rate and cannot buy an advantage for the adaptive rule. After the fix: 0 of 26,064 mismatches | `test_tie_convention_is_declared_and_conservative`, `test_tie_convention_makes_the_two_rule_forms_agree_at_an_exact_tie`, `test_pilot_history_records_the_profiling_run_that_found_it` | Closed |

Suite after the v2.2 amendment: **197 passed** (192 + 3 tie-convention guards + 2 run-history guards).


---

## Phase-2A results audit (second author review, 2026-09-13)

Not a protocol amendment -- the DGP, $F$, seeds, masks, target, $\delta$, metrics and objectives
in `phase2a-missing-support-v2.2` are unchanged, and no design element was touched. This is a fix
to the RESULTS document (PHASE2A_RESULTS.md) and to the reporting code, found by re-checking the
confirmatory artifact against the protocol's own text.

| # | Finding | Fix | Guard | Status |
|---|---|---|---|---|
| P30a | PHASE2A_RESULTS.md called support-aware's record "absolutely safe" / "zero sign or margin violations", which is stronger than the evidence: Layer 1 has zero violations as an algebraic consequence of the envelope under exact cell probabilities, but Layer 2's containment rate is $0.9969 < 1$ on these very conditions, so the plug-in envelope does not always contain the true contrast even though no violation happened to follow from it in this grid | Rewritten to "no observed sign or margin violations in the evaluated heterogeneous-omega conditions", with the L1 (exact-information consequence) vs L2 (empirical, not a guarantee) distinction stated explicitly | manual review of PHASE2A_RESULTS.md wording | Closed |
| P30b | The "91.4 % unresolved, over 552 conditions" figure was pooled across ALL masking families (random\_k, stress\_extreme, stress\_adverse\_sign, structural, heterogeneous\_omega) and placed next to a containment figure (0.9969) scoped to heterogeneous\_omega only -- a scope/denominator mismatch. The heterogeneous\_omega-only figure is $84.33\%$ over $32$ contributing conditions (of 36; 4 have no data) | Both numbers now reported with their scope named explicitly: the pooled figure labelled as pooled-across-families, the heterogeneous\_omega figure as the one relevant to the H2 discussion | manual review of PHASE2A_RESULTS.md wording | Closed |
| P30c | Section 1 declares "uncertainty is computed on the difference in metrics between rules, by seed-level cluster bootstrap" for H2, but the classification in `confirm_report.json` compared point-estimate means only -- the paired bootstrap on the difference, promised by the protocol, was never implemented. The dominated/non-dominated labels were therefore descriptive on the realized grid, not a statistical claim | `phase2a_h2_uncertainty.py` replays `run_condition()` on the same frozen config and seeds, restricted to heterogeneous\_omega, and bootstraps the SEED-PAIRED difference between the adaptive rule and every fixed-threshold point. A bug found while building it -- NaN comparisons silently falling through to `non_dominated_and_distinct` instead of `unavailable` -- was fixed and regression-tested. Resulting labels are IDENTICAL in count to the point-estimate table (16 dominated / 16 unavailable / 4 non-dominated-and-distinct / 0 / 0), now each backed by a bootstrap CI on the paired difference rather than a point comparison | `test_h2_uncertainty_artifact_matches_this_config_and_covers_every_block`, `test_h2_uncertainty_does_not_silently_relabel_na_as_non_dominated`, `test_h2_uncertainty_agrees_with_point_estimate_label_counts` | Superseded by P30d |
| P30d | The bootstrap in P30c above computed `nanmean(a[idx] - b[idx])` per replicate -- elementwise subtraction *before* averaging, so any seed where either rule has no value turns NaN for the *pair* at that seed and drops from both sides at once. That is a different, unreported estimand from the two operating-point means being differenced, each of which is its own rule's average over its own contributing seeds. Concrete check: L1 `constructed_gap_pair` $\rho=0.8$ vs $t=0$, correct `nanmean(a)-nanmean(b)` $=-0.192614$ (77 of 200 seeds where support\_aware decided); the buggy code gave $-0.154762$. Minimal counterexample: `a=[0,NaN]`, `b=[1,0]` should give $0-0.5=-0.5$, the buggy code gave $0-1=-1.0$. This also means `classify_with_uncertainty()`'s labels (P30c) were computed from the wrong CI and cannot be trusted even though the label counts happened to match | Rewrote the bootstrap as `macro_diff_ci()`: per replicate, `nanmean(a[idx], axis=1) - nanmean(b[idx], axis=1)` with the *same* resampled seed indices on both sides, and the point estimate is `nanmean(a)-nanmean(b)`, not `nanmean(a-b)`. `contributing_a`/`contributing_b` reported separately; an all-NaN resample on one side is dropped from that replicate only, not treated as zero. `classify_with_uncertainty()` and its 4-label output were removed entirely -- the four-way classification stays exactly the one already in `confirm_report.json` (point estimates, descriptive on the realized grid, per protocol §7); this script now reports a paired CI (support\_aware vs `standardized_t=0`, the rule used throughout PHASE2A_RESULTS.md) per block and does not re-derive or relabel anything. PHASE2A_RESULTS.md's CI numbers and its "the disagreement is not noise" line (both downstream of the buggy CI) were rewritten: correct CI stated with an explicit pointwise/non-simultaneous caveat, and absence-of-dominance is no longer conflated with non-dominance | `test_paired_diff_ci_uses_nanmean_of_means_not_nanmean_of_the_difference`, `test_h2_uncertainty_reports_na_not_zero_when_a_side_has_no_seed`, `test_h2_uncertainty_artifact_matches_this_config_and_covers_every_block` | Closed |

Suite after this audit: **200 passed** (197 + 3 new guards) after P30c; unchanged at **42 passed** in
`test_phase2a_protocol.py` after P30d (2 guards tied to the removed `classify_with_uncertainty()`
output replaced by 2 guards on the corrected estimator, net zero). Logged as runs
`h2-uncertainty-completion` (29.2 CPU-seconds, superseded numbers) and `h2-uncertainty-estimand-fix`
(65.8 CPU-seconds, current) in `results/phase2a/run_history.json`; confirmatory budget now 0.457 of 8
CPU-hours; total 0.676 of 9 CPU-hours planned.
