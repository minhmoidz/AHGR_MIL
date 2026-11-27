# Reproducibility Guide — Revised Submission

**Project:** Support-Aware Benchmark Evaluation & Confound-Aware Benchmark Validator (CABV)  
**Paper Title:** When Can We Trust Model Rankings? Support-Aware Evaluation of Pathology Foundation Models  
**Conference:** SoICT 2026  
**Artifact Root:** `/home/minhtt/Gmmamba_ours/soict_siteconfound`

---

## 1. System Requirements & Environment

### Software Dependencies
- **OS:** Linux x86_64 (Ubuntu 22.04 LTS or compatible)
- **Python:** 3.10+ (tested with Python 3.13)
- **Core Python Packages:** `numpy`, `pandas`, `scipy`, `pypdf`, `pytest`, `pyarrow`
- **TeX Engine:** `tectonic` (self-contained, automated package fetching)
- **CLI Proxies (Optional for token efficiency):** `rtk` (Rust Token Killer), `headroom`

---

## 2. Quick Verification (Unit Tests)

To run the entire test suite (bounds engine, dominance graphs, decision rules,
Clopper--Pearson intervals, estimand consistency, tie audits, the Phase-1 correctness
guards, and the PDF page-limit check):

```bash
# From workspace root (/mnt/data/minhtt/Gmmamba_ours)
python3 -m pytest soict_siteconfound/ -q
```

Expected output:
```text
======================== 197 passed in ~13s ========================
```

(142 after Phase 1; +8 from the Phase-1.1 closure audit — fold-aggregated estimand, the
$2\omega$ pairwise width, the diagonal achievable set; +2 post-Phase-1.1 clarifications —
endpoint sharpness vs interval identification, connectedness as a sufficient condition, and the
support-aware/standardized threshold identity; +25 freeze guards for the Phase-2A v2 protocol and
+5 for its analytic oracle, none of which run a Phase-2A condition.)

The Phase-1 guards added in `test_pairwise_bounds.py` and `test_paper_pdf_compliance.py`
are the ones that would catch the errors the Phase-1 pass found:

| Test | Would have caught |
|---|---|
| `test_duplicate_key_fails_closed` | joining Camelyon predictions on non-unique `patch_id` |
| `test_composite_key_pairs_all_units` | pairing on `(slide_id, patch_id)` keeps all 5,459 units |
| `test_metadata_mismatch_fails_closed` | rows paired across different slides or labels |
| `test_unmatched_records_are_not_silent` | records dropped without a report |
| `test_target_weights_must_be_valid` | empty or negative-mass target $Q$ |
| `test_support_universe_counts_target_cells_not_observed_cells` | $\omega$ computed over the wrong universe |
| `test_site_only_lookup_exact_value_under_uniform_labels` | an interval attached to an X-invariant rule that has an exact value |
| `test_fold_aggregation_weights_sum_to_one` | $\sum_k \pi_k \ne 1$ |
| `test_outer_envelope_is_not_sharp_when_predictors_agree` | calling the outer envelope sharp |
| `test_paper_headline_numbers_match_pilot_artifact` | prose numbers drifting from the artifacts |
| `test_simulation_protocol_and_coarsening_are_as_declared` | `margin=0.0` vs a declared $\delta=0.01$; a 4,000- vs 16,000-observation oracle; `hash()`-based coarsening |
| `test_content_ends_within_page_limit` / `test_conclusion_and_disclosure_are_inside_the_limit` | main content spilling past page 12 |

> **Caveat — please do not drop this when quoting the test count.** These tests constrain
> the bounds engine's contracts, the declared protocols, and the manuscript's numbers
> *relative to the stored artifacts*. **A green test suite does not certify that the
> training and inference code which produced those prediction artifacts is correct.** Many
> passing unit tests are not, by themselves, evidence that the empirical pipeline is right.

---

## 3. Step-by-Step Reproduction Pipeline

### Step 3.1: Protocol & Split Validation (Section 4)
Audits the TCGA benchmark splits for patient leakage, site overlap, and support violations:

```bash
python3 soict_siteconfound/validate_protocol.py \
  --split-root Meta_Ours/w8yi_suite/common/splits \
  --out soict_siteconfound/results/protocol_validation.json
```

Outputs:
- `soict_siteconfound/results/protocol_validation.json`: Classification verdicts including `EMPIRICAL-TARGET-SUPPORT-VIOLATION` and `SITE-SHORTCUT-PRONE`.

---

### Step 3.2: OOF Estimand & Fold Audit (Section 7.1 & Table 3)
Calculates patient-level predictions, fold weights $\pi_k$, observed/missing target mass, and the $0.628$ width explanation:

```bash
python3 soict_siteconfound/audit_oof_estimand.py
```

Outputs:
- `soict_siteconfound/results/revision_v6/oof_estimand.json`: Formal estimand definitions and aggregate envelopes.
- `soict_siteconfound/results/revision_v6/oof_fold_audit.csv`: Per-fold numbers ($k, n_k, \pi_k, m_k, \omega_k, L_k, U_k$).
- `soict_siteconfound/results/revision_v6/tab_oof_fold_audit.tex`: TeX table snippet for fold audit.

---

### Step 3.3: Masked-Acquisition Policy Tie Audit (Section 7.3 & E8)
Audits the 16 conditions (mask size $\times$ target $\times$ weighting) for policy rank stability and tie handling:

```bash
python3 soict_siteconfound/audit_e8_ties.py
```

Outputs:
- `soict_siteconfound/results/revision_v6/e8_policy_tie_summary.json`: Summary confirming missing-first is minimum across 16 conditions, strictly lowest in 12 multi-cell conditions, and tied in 4 one-hidden-cell conditions.
- `soict_siteconfound/results/revision_v6/e8_policy_tie_audit.csv`: Detailed condition-by-condition breakdown.

---

### Step 3.4: Camelyon pairwise pilot (Section 8)

Pairs the two encoders on the **reference split** and runs the masked audit. Run from the
workspace root — the split paths in `run_pilot_study.py` are resolved relative to it.

```bash
python3 soict_siteconfound/run_pilot_study.py
```

Declared inputs (do not substitute):

| Role | Artifact | Rows / slides |
|---|---|---|
| ResNet-50 | `results/revision_v4_round4/external_predictions.parquet` | 5,459 / 28 |
| Phikon | `results/revision_v5/w2_phikon/final_verified/external_predictions.parquet` | 5,459 / 28 |
| **Superseded — must not be paired with the Phikon file** | `results/revision_v4/external_predictions.parquet` | 5,528 / **25** |

Join key: `["slide_id", "patch_id"]`. `patch_id` alone is not unique across slides; the
engine now raises rather than silently de-duplicating. Expected uniform-target contrast:
**+0.053373** (Phikon over ResNet-50), $\omega=0$ on the full split.

Outputs: `results/pilot_camelyon_mask_audit.csv`, plus pooled/standardized resolution rates
and the unmatched-record counts.

### Step 3.5: Controlled simulation and coarsening (Sections 5.1 and 6.1)

```bash
python3 soict_siteconfound/run_extended_experiments.py
```

Protocol constants are declared at the top of the script and were fixed **before** the
re-run: `N_SITES=8`, `N_PER_SITE=100`, `ORACLE_PER_SITE=2000` (so `ORACLE_N=16000`),
`MARGIN=0.01`, 50 seeds, $\rho\in\{0,0.2,0.4,0.6,0.8,0.9\}$. The margin was **not** tuned to
the outcome. Coarsening reads the documented GDC map
(`results/revision_v3/source_mapping.csv`), not a salted `hash()`.

Outputs: `results/simulation_trials_rho_*.csv` (per-trial),
`manuscript/tables/tab_simulation_comparison.tex`.

### Step 3.6: Table Generation
Compiles manuscript tables from verified results:

```bash
python3 soict_siteconfound/build_tables.py
```

Outputs:
- `soict_siteconfound/manuscript/tables/tab_consequence.tex` (Table 3)
- `soict_siteconfound/manuscript/tables/tab_certificate.tex` (Table 2)
- `soict_siteconfound/manuscript/tables/tab_v5_encoders.tex` (Table 4)

Generated tables carry a `% Generated by ... -- do not edit.` header and must never be
hand-edited; `tab_inference.tex` and `tab_v5_audit.tex` are still generated but are cited
from the text rather than printed, to stay inside the page limit.

---

### Step 3.7: PDF Compilation & Page Limit Verification

SoICT allows **12 pages excluding references** (Springer CCIS/LNCS, `llncs.cls`).

```bash
cd soict_siteconfound/manuscript
/opt/anaconda3/bin/tectonic paper.tex
```

Verify with the committed test rather than by eye — checking that the *word* "Conclusion"
appears on page 12 would pass even if the section body ran onto page 13:

```bash
python3 -m pytest soict_siteconfound/test_paper_pdf_compliance.py -q
```

This asserts that (a) the reference list begins no later than page 13 and that page 13
starts with it, (b) the last page carrying conclusion or disclosure material is $\le 12$,
and (c) no `??` survives anywhere in the PDF. Current state: 15 pages total, main content
ends on page 12 (39 typeset lines, last line the Disclosure of Interests), references on
pages 13–15.

**Phase-1.1 note on how page 12 is held.** The Phase-1.1 corrections added text, which pushed
the conclusion onto page 13. It was brought back by *editorial compression only* — removing
widow lines by shortening paragraphs — with no experiment, table, number, citation or hedge
removed. Two artifacts are retained in the source but wrapped in `\iffalse … \fi` so they do
not consume main-text pages: the figure `fig:cabv_overview` and the full fold-audit table
`tab:oof-fold-audit`. Both remain reproducible from the artifacts
(`results/revision_v6/`, Step 3.2). If further content is added, the compression budget is
close to exhausted and a content cut must be chosen by the authors; candidates are listed in
`PHASE1_1_SUMMARY.md` §6.

---

## 4. Key Artifacts & Manifests

| File / Directory | Description | Status |
| :--- | :--- | :--- |
| `soict_siteconfound/manuscript/paper.pdf` | Final compiled PDF (15 pages, letter format) | Verified |
| `soict_siteconfound/REVIEW_RESPONSE.md` | Point-by-point response to all reviewer concerns | Complete |
| `soict_siteconfound/PROOFS.md` | Full proofs for Proposition 1 and Theorem `thm:pairwise` (the manuscript carries sketches and cites this file) | Complete |
| `soict_siteconfound/PHASE1_1_TRACKER.md` | Phase-1.1 issue ledger P11–P19 with per-item evidence | Closed |
| `soict_siteconfound/PHASE1_1_SUMMARY.md` | Phase-1.1 before/after report (sizes, numbers changed, what was not cut) | Complete |
| `snapshots/pre_phase1_1_20260913/` | Immutable pre-Phase-1.1 source + PDF + `MANIFEST.sha256` | Verified |
| `soict_siteconfound/PHASE2A_PROTOCOL.md` | Pre-registered Phase-2A design (v2.2), metrics, interpretation rules, pilot history, compute budget | Frozen; profiling and confirmatory runs executed, logged in `results/phase2a/run_history.json` |
| `soict_siteconfound/results/phase2a/h2_uncertainty.json` | Seed-level cluster bootstrap on paired rule-metric differences for H2 (completes protocol section 1) | Generated |
| `soict_siteconfound/phase2a_config.json` | Frozen Phase-2A grid, v2.2 (SHA256 `dcd6f1e2…37cd0f8a`; v2.1 `3d508743…d07d6216`, v2 `2214815b…5cbc6cf` and v1 `31c1a579…f095539` recorded as superseded), guarded by `test_phase2a_protocol.py` | Frozen; DGP unchanged from v2, tie convention added in v2.2 |
| `soict_siteconfound/phase2a_oracle_check.py` | Layer-1 analytic oracle plus its validation run | Validated |
| `soict_siteconfound/results/phase2a/oracle_validation.json` | 144 cells vs 25k patches/cell: max deviation 0.010, max \|z\| 2.85; six degenerate/tie checks | Generated |
| `soict_siteconfound/results/revision_v6/` | OOF audit and E8 tie audit result artifacts | Generated & Tested |
| `soict_siteconfound/results/revision_v5/e8_final_verified/` | Full enumeration of 427 masks across 4 policies | Complete |
| `soict_siteconfound/revision_v5/FINAL_ARTIFACT_SHA256SUMS.txt` | SHA256 checksums of core data and model files | Verified |

---

## 5. Remaining Author Decisions

Before final camera-ready submission, authors must provide:
1. Author names, affiliations, email addresses, and ORCID identifiers in `paper.tex`.
2. Funding grant numbers and Competing Interests statements in `\begin{credits}`.
3. Official GitHub repository URL when public release is finalized.
