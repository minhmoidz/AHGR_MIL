# Claim-evidence audit

| Headline claim | Value | Status | Source artifact or check |
|---|---:|---|---|
| TCGA-Lung size | 946 patients; 1,043 slides; 68 TSS; 2 labels | [EXISTING RESULT] | Frozen registry audit; table-generation tests |
| Uniform raw-TSS registry missing mass | 0.500 | [EXISTING RESULT] | `results/revision_target_q/target_summary.csv` reproduces it |
| Uniform institution registry missing mass | 0.170732 (reported 0.171) | [EXISTING RESULT] | Same artifact; `source_mapping.csv` |
| Uniform raw-TSS fold-mixture missing mass | 0.627938 (reported 0.628) | [EXISTING RESULT] | `target_summary.csv` |
| Uniform institution fold-mixture missing mass | 0.382922 (reported 0.383) | [EXISTING RESULT] | `target_summary.csv` |
| Seven-target generic pair result | 0/3 resolved for each target | [NEW VERIFIED RESULT] | `target_summary.csv`, margin 0.01 |
| Brier-utility result | 0/3 resolved for both reported targets | [NEW VERIFIED RESULT] | `bounded_utility_sensitivity.csv` |
| MIL-A–MIL-B raw-uniform envelope | [-0.629228, 0.626648] | [NEW VERIFIED RESULT] | `pairwise_target_sensitivity.csv` |
| MIL-A–MIL-B institution-uniform envelope | [-0.385061, 0.380782] | [NEW VERIFIED RESULT] | Same artifact |
| PathoROB reference size | 5,459 patches; 28 slides; 5 centers; 2 labels | [EXISTING RESULT] | Joined frozen PathoROB predictions and prior audit |
| Complete finite-reference accuracies | Phikon 0.9644326; ResNet-50 0.9111; gap 0.0533726 | [EXISTING RESULT] | Frozen masked-reference artifacts and table tests |
| Mask count | 427 total | [EXISTING RESULT] | 10 + 45 + 120 + 252 masks |
| Five-cell standardized reversal | 53/252 = 21.0% | [EXISTING RESULT] | `tab_final_masking.tex` source artifact |
| Initial CABV decisions | 0/427 | [EXISTING RESULT] | Masked-reference audit |
| Reveal trajectories | 64,050 | [EXISTING RESULT] | Decision replay manifest/tests |
| Five-cell certification | mass-greedy 18.8%; missing-first 13.2% | [EXISTING RESULT] | `tab_final_decision.tex`; decision-extension tests |
| Five-cell AUWBC | mass-greedy 0.2486; missing-first 0.2847 | [EXISTING RESULT] | Same artifacts |
| Simulation abstention | 84.3% macro-average where defined | [EXISTING RESULT] | Phase-2A frozen summary/table tests |
| Page limit | body/disclosure pages 1–12; references pages 13–14 | [NEW VERIFIED RESULT] | Final `paper.pdf` page extraction |

Interpretive statements about support, abstention and target dependence are labeled as finite-reference or support-only conclusions. No entry establishes causal shortcut use, a deployment distribution, population confidence coverage for cross-validation, or independent cohort replication.

