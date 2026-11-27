# Numerical provenance audit

This audit traces the requested manuscript values to checked-in data products
or deterministic table builders. Manuscript agreement alone was not treated as
provenance.

## TCGA registries and support

| Reported value | Artifact / deterministic calculation | Status |
|---|---|---|
| Lung: 946 patients, 1,043 slides, 68 raw TSS | `results/metadata_audit.json` (`lung.n_patients`, `n_slides`, `n_tss`); independently repeated in `results/identifiability_certificates.json` | traced |
| Kidney: 894 patients, 924 slides, 55 raw TSS | Same artifacts, `kidney` fields | traced |
| Raw-TSS coverage 0.500 (lung), 0.333 (kidney) | `results/identifiability_certificates.json`: 68/136 and 55/165 observed cells | traced |
| Uniform institution registry \(\omega=0.171\) | `results/revision_target_q/target_summary.csv`: 0.17073170731707318 | traced |
| Uniform raw-TSS fold-mixture \(\bar\omega=0.628\) | Same artifact: 0.6279380674045516 | traced |
| Uniform institution fold-mixture \(\bar\omega=0.383\) | Same artifact: 0.3829216727685247 | traced |

## Target sensitivity and bounded-utility checks

The five target-sensitivity rows come from
`results/revision_target_q/pairwise_target_sensitivity.csv`; the rounded
manuscript values are:

| Target | Exact lower | Exact upper | Printed |
|---|---:|---:|---:|
| \(Q_{\rm obs}\), raw TSS | -0.05097893143011346 | 0.05262408829464285 | [-0.051, 0.053] |
| \(Q_{0.5}\), raw TSS | -0.3401035512669526 | 0.3396360259999761 | [-0.340, 0.340] |
| \(Q_{\rm sw}\), raw TSS | -0.5254894657150568 | 0.5263120441473215 | [-0.525, 0.526] |
| Uniform raw TSS | -0.6292281711037928 | 0.6266479637053104 | [-0.629, 0.627] |
| Uniform institution | -0.38506135695263216 | 0.3807819885844173 | [-0.385, 0.381] |

`results/revision_target_q/bounded_utility_sensitivity.csv` gives the Brier
utility MIL-A--MIL-B envelopes -0.6294806078358047 to 0.6263955269732986 and
-0.385480032508164 to 0.3803633130288855, printed as **[-0.629, 0.626]** and
**[-0.385, 0.380]**.

The ABMIL values were checked directly from frozen
`results/abmil_patient_oof.csv` and `results/hier_patient_oof.csv`, using the
same `target_q_pairwise_sensitivity.evaluate_target` and
`pairwise_bounds_engine` fold-mixture calculation plus
`results/revision_v3/source_mapping.csv` for institution grouping:

- raw TSS: exact -0.6229789326679482 to 0.6328972021411551, printed
  **[-0.623, 0.633]**;
- institution: exact -0.37469676637610944 to 0.39114657916094, printed
  **[-0.375, 0.391]**.

## Seen/unseen, site probe, and calibration

| Reported value | Artifact / calculation | Status |
|---|---|---|
| 713 seen and 233 unseen patients | `results/hier_patient_oof.csv`, counts by frozen `seen_tss`; total 946 | traced |
| MIL-A accuracy 0.937 seen, 0.811 unseen | `results/inference_supplement.json`: 0.9368863955119214 and 0.8111587982832618 | traced |
| Site-probe balanced accuracy 0.915 LUAD, 0.901 LUSC | `results/site_probe_summary.json`: 0.9153691620614222 and 0.9005794552669553 | traced |
| Probe chance 0.067 LUAD, 0.063 LUSC | Same artifact: 1/15 = 0.06666666666666667 and 1/16 = 0.0625 | traced |
| Null-calibration coverage 0.933 at nominal 0.95 | `results/revision_v3/null_calibration.json`: empirical coverage 0.9325, nominal level 0.95 | traced |

## PathoROB finite reference and masking

| Reported value | Artifact / calculation | Status |
|---|---|---|
| 5,459 reference patches | `results/revision_v5/w2_phikon/final_verified/run_manifest.json`: `n_reference=5459`; paired reference artifact hash is recorded in the manifest | traced |
| 28 reference slides | `results/decision_extension/reference_units.csv`, 28 slide rows; the pilot join validates the same 5,459 units | traced |
| Phikon 0.964 | `results/revision_v5/w2_phikon/final_verified/metrics.csv`: slide-equal target accuracy 0.9644326147042566 | traced |
| ResNet-50 0.911 | `results/revision_v4_round4/external_masking_results.csv`, complete-support row: 0.9111 | traced |
| Complete-reference gap 0.053 | `results/pilot_camelyon_mask_audit.csv`: `oracle_truth=0.053372581536760645` | traced |
| 427 masks; counts 10, 45, 120, 252 for \(k=1,2,3,5\) | Same CSV, row counts by `mask_size`; also `results/revision_v5/e8_aggregated_final/aggregate_manifest.json` | traced |
| 53/252 standardized reversals = 21.0% | Same CSV: 53 five-cell rows have `fsd_std=True`; 53/252 = 0.210317... | traced |

## Acquisition replay

`results/decision_extension/verification.json` records **64,050** trajectories,
all-step containment, nestedness, zero false margin declarations, and the
mass-greedy width-optimum check. `results/decision_extension/summary.csv`
contains the exact five-cell results:

| Policy | Exact mean AUWBC | Exact budget-10 certification | Printed AUWBC | Printed certification |
|---|---:|---:|---:|---:|
| Mass-greedy | 0.2486243386243385 | 0.18835978835978837 | 0.2486 | 18.8% |
| Missing-first | 0.2846949735449734 | 0.13214285714285715 | 0.2847 | 13.2% |
| Uniform-cell | 0.2897945326278658 | 0.14669312169312168 | 0.2898 | 14.7% |
| Target-weighted | 0.31100418871252195 | 0.1349206349206349 | 0.3110 | 13.5% |
| Uniform-slide | 0.3192184523809523 | 0.11084656084656085 | 0.3192 | 11.1% |

For three-cell masks, the same artifact gives certification rates 0.966111...,
0.959444..., 0.962777..., 0.962777..., and 0.958888..., printed as **96.6%**,
**95.9%**, **96.3%**, **96.3%**, and **95.9%**. Mass-greedy's five-cell
censored fraction is 0.8116402116402116, printed as **81.2% unresolved**.

The five-row display is generated in
`manuscript/tables/tab_final_decision.tex`; the source manifest records hashes
for the frozen paired prediction artifacts and mask family.

## Provenance outcome

- Every user-listed headline number was traced to an artifact or a deterministic
  calculation from frozen artifacts: **YES**.
- Unresolved provenance items: **none among the requested headline values**.
- New model training performed during this audit: **NO**.
- Scientific values changed: **NO**.
