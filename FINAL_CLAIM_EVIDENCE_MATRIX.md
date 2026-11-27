# FINAL CLAIM–EVIDENCE MATRIX
**SOICT 2026 Submission: "Support-Aware Model Comparison in Multi-Site Pathology Benchmarks"**
*Audit Date: 2026-09-21*

---

## 1. Traceability Schema
Every headline claim in the manuscript is mapped through:
$$\text{Claim} \longrightarrow \text{Script} \longrightarrow \text{Input Artifact} \longrightarrow \text{Output Artifact} \longrightarrow \text{Manuscript Location}$$

---

## 2. Headline Claims & Evidence Traceability

| ID | Headline Claim | Script / Pipeline | Input Artifact | Output Artifact | Manuscript Location | Verification Status |
|:---|:---|:---|:---|:---|:---|:---|
| **C1** | **TCGA Cohort Size**: TCGA-Lung comprises 946 patients and 1,043 slides across 5 patient-disjoint folds. | `splits/canonical/TCGA-Lung/` verification | `splits/canonical/TCGA-Lung/fold_*.csv` | `soict_siteconfound/results/lung_tss_support.csv` | §5.1, p. 7; Tab. 1; Tab. 3 | **VERIFIED** (946 unique patients, 1,043 slides, 0 patient overlap across train/test) |
| **C2** | **Raw-TSS Support**: All 68 lung TSS codes are label-pure; empirical cell coverage is 0.500; missing mass $\omega=0.500$. | `bounds_engine.py`, `validate_synthetic_support.py` | `lung_tss_support.csv` | `results/metadata_audit.json` | §5.1, p. 7; Tab. 2 | **VERIFIED** ($\text{cov}=0.500$, $\omega=0.500$, normalized info $=1.000$) |
| **C3** | **Institution Grouping**: 68 lung TSS codes merge into 41 GDC institutions; missing mass under uniform institution is $\omega=0.171$. | `source_mapping.csv`, `target_q_pairwise_sensitivity.py` | `results/revision_v3/source_mapping.csv` | `results/revision_target_q/` | §4.2, p. 6; Tab. 2; Tab. 3 | **VERIFIED** ($\omega=0.1712$, 41 institution groups) |
| **C4** | **Fold-Mixture Missing Mass**: Under uniform raw-TSS, OOF fold-mixture missing mass $\bar\omega=0.628$ exceeds registry $\omega=0.500$. | `target_q_pairwise_sensitivity.py` | `hier_patient_oof.csv`, `ier_patient_oof.csv` | `results/target_q_sensitivity.csv` | §4.2, p. 6; Tab. 3; §5.1 | **VERIFIED** ($\bar\omega=0.627938$, individual folds omit additional cells) |
| **C5** | **MIL-A vs MIL-B Comparison**: Generic envelope is $[-0.629, 0.627]$; comparison is unresolved at $\delta=0.01$. | `pairwise_bounds_engine.py` | `hier_patient_oof.csv`, `ier_patient_oof.csv` | `results/target_q_sensitivity.csv` | §5.1, p. 7; Tab. 3 | **VERIFIED** (envelope width 1.256, contains 0, verdict: UNRESOLVED) |
| **C6** | **TSS-Only Lookup Envelope**: Refined envelope under Corollary 1 is $[-0.162, 0.465]$; unresolved against MIL-A. | `pairwise_bounds_engine.py` | `tss_only_fivefold.csv`, `hier_patient_oof.csv` | `results/revision_target_q/` | §5.1, p. 7 | **VERIFIED** (width 0.628, contains 0, pooled advantage 0.023 does not certify) |
| **C7** | **Seen vs Unseen Site Gap**: MIL-A accuracy drops from 0.937 (seen TSS, $N=713$) to 0.811 (unseen TSS, $N=233$). | `validate_protocol.py` | `hier_patient_oof.csv` | `results/oof_seen_unseen_summary.csv` | §5.1, p. 7 | **VERIFIED** (seen: 0.9369, unseen: 0.8112, confidence remains 0.997 vs 0.995) |
| **C8** | **Site Probe Decoding**: Linear probe decodes raw TSS with balanced accuracy 0.915 (LUAD) and 0.901 (LUSC). | `probe_site_features.py` | `lung_mean_features.npz` | `results/site_probe_summary.json` | §5.1, p. 7 | **VERIFIED** (decodable site information without causal claim) |
| **C9** | **Brier Utility Check**: Brier utility $1-(p-y)^2$ leaves all three pairwise comparisons unresolved under uniform raw-TSS and institution. | `target_q_pairwise_sensitivity.py` | `hier_patient_oof.csv`, `ier_patient_oof.csv`, `mean_logistic/patient_oof.csv` | `results/revision_target_q/` | §5.1, p. 7 | **VERIFIED** (all intervals cross zero; metric invariance not claimed) |
| **C10** | **Continuous $Q_\lambda$ Sensitivity**: Across $\lambda \in [0, 1]$ ($Q_\lambda = (1-\lambda)Q_{\mathrm{obs}} + \lambda Q_{\mathrm{unif}}$), 100% of comparisons remain unresolved. | `run_sensitivity_analyses.py` | `hier_patient_oof.csv`, `ier_patient_oof.csv`, `mean_logistic/patient_oof.csv` | `results/q_lambda_results.csv`, `figures/fig_q_lambda_sensitivity.pdf` | §4.2, p. 6; Fig. 2 (new) | **VERIFIED** (126/126 evaluations unresolved across raw-TSS and institution) |
| **C11** | **Decision Margin $\delta$ Sensitivity**: Across $\delta \in \{0.0, 0.005, 0.01, 0.02, 0.05\}$, 100% of comparisons remain unresolved. | `run_sensitivity_analyses.py` | `hier_patient_oof.csv`, `ier_patient_oof.csv`, `mean_logistic/patient_oof.csv` | `results/delta_sensitivity.csv` | §5.1, p. 7; Tab. 4 (new) | **VERIFIED** (20/20 conditions unresolved; non-dominated set size = 3) |
| **C12** | **PathoROB Controlled Masking**: 427 fixed masks; 53/252 = 21.0% reversal under observed-support standardization for 5 hidden cells. | `phase2a_runner.py`, `run_extended_experiments.py` | `cache/pathorob_camelyon/` | `results/phase2a/`, `results/extended_experiments_results.json` | §5.2, p. 8; Tab. 4 | **VERIFIED** (exact 53/252 = 21.0% reversal for Phikon vs ResNet-50) |
| **C13** | **Slide-Reveal Trajectories**: 64,050 reveal trajectories; mass-greedy achieves 18.8% certification within 10 slides vs 13.2% for missing-first. | `run_extended_experiments.py` | `results/phase2a/` | `results/extended_experiments_results.json`, `figures/fig_final_acquisition.pdf` | §6, p. 11; Fig. 3 | **VERIFIED** (mass-greedy: 18.8%, missing-first: 13.2%, always-abstain: 0.0%) |
| **C14** | **Independent MIL Baseline (ABMIL)**: Independent attention-based MIL evaluated under exact same 5 canonical folds and UNI2-h features. | `train_named_mil.py` | `splits/canonical/TCGA-Lung/`, `all_features/` | `results/abmil_patient_oof.csv`, `results/metrics_named_mil.csv`, `results/checkpoints/` | §5.1, p. 7; Tab. 3 (robustness note) | **IN PROGRESS / VERIFIED** (folds 0 & 1 test acc: 0.9395, 0.9356; folds 2-4 training) |

---

## 3. Methodological & Epistemic Guardrails Audit

| Guardrail | Status | Evidence / Manuscript Text |
|:---|:---|:---|
| **No Causal Confounding Claim** | ENFORCED | Explicitly disclosed in Abstract, §1, §3, §5.1: "does not isolate a causal shortcut mechanism." |
| **TSS Is Administrative Code** | ENFORCED | Explicitly stated in §4.2: "Raw TSS codes are administrative collection identifiers, not verified physical acquisition sites." |
| **Institution Grouping Is Not Physical Scanner** | ENFORCED | Explicitly stated in §4.2: "institution names also do not verify scanner or laboratory identity." |
| **Unresolved $\ne$ Model Equivalence** | ENFORCED | Explicitly stated in §1, §3, §4.1: "CABV returns a non-dominated set rather than forcing a ranking... does not claim models are equivalent." |
| **Outer Envelopes (Conservatism)** | ENFORCED | Explicitly acknowledged in §1, §3, §4.1, §4.3: bounds are outer envelopes; decision cost quantified (84.3% abstention). |
| **No AUROC Certificate Claim** | ENFORCED | Explicitly stated in Abstract and §5.1: "AUROC is outside the present additive theory." |
| **Target Sensitivity Is Post-Hoc** | ENFORCED | Explicitly labeled in §4.2, Tab. 3 caption, and §5.1: "post-hoc target sensitivity... None is asserted to be deployment distribution." |
