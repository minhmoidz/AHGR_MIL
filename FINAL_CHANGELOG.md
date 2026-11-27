# FINAL CHANGELOG
**SOICT 2026 Submission: "Support-Aware Model Comparison in Multi-Site Pathology Benchmarks"**
*Audit Date: 2026-09-21*

---

## Overview of Changes
All modifications made during this 5-day strengthening pass strictly adhere to the non-negotiable constraints:
1. **Registered Metadata Preservation**: The registered abstract ("all six comparisons among four audited predictors remain unresolved") is preserved verbatim. ABMIL is incorporated as an additional independent-family robustness check.
2. **Page Budget**: The main text remains strictly within 12 pages (14 pages total including 2 pages of references), without shrinking fonts, altering margins, or using negative-vspace layout hacks.
3. **No Theory Inflation**: No new AUROC bounds or unverified causal claims are introduced.
4. **Data Traceability**: Every added number is backed by a frozen artifact in `results/`.

---

## Detailed File-by-File Changes

### 1. `soict_siteconfound/manuscript/references.bib`
- **[ADDED]** `@article{jahanifar2025domain}`:
  - Authors: Mostafa Jahanifar, Manahil Raza, Kaiming Xu, et al.
  - Title: *Domain Generalization in Computational Pathology: Survey and Guidelines*
  - Venue: *ACM Computing Surveys*, Vol. 57, No. 11, Article 285, 2025. DOI: `10.1145/3724391`.
- **[ADDED]** `@article{zamanitajeddin2024benchmarking}`:
  - Authors: Neda Zamanitajeddin, Mostafa Jahanifar, Kesi Xu, Fouzia Siraj, Nasir Rajpoot.
  - Title: *Benchmarking Domain Generalization Algorithms in Computational Pathology*
  - Venue: *arXiv preprint arXiv:2409.17063*, 2024.

### 2. `soict_siteconfound/manuscript/body_final.tex`
- **Section 2 (Related Work, p. 2)**:
  - Added citation and positioning of recent 2024–2025 domain generalization surveys and benchmarks (`jahanifar2025domain`, `zamanitajeddin2024benchmarking`).
  - Strengthened the conceptual distinction: domain generalization benchmarks evaluate transfer across centers, whereas CABV audits whether the benchmark data possess empirical support for the requested site–label comparison estimand.
- **Section 4.2 (Target Sensitivity, p. 6)**:
  - Added explicit discussion of the continuous $Q_\lambda = (1-\lambda)Q_{\mathrm{obs}} + \lambda Q_{\mathrm{unif}}$ sensitivity analysis.
  - Disclosed that across 21 evaluated values $\lambda \in [0, 1]$ and across both raw-TSS and normalized institution groupings, 100% of pairwise envelopes contain zero and all comparisons remain unresolved.
- **Section 5.1 (TCGA-Lung Case Study, p. 7)**:
  - Added reporting of the decision-margin sensitivity analysis across $\delta \in \{0.0, 0.005, 0.01, 0.02, 0.05\}$.
  - Reported that the uncertified status is stable across all margins (even at $\delta=0.0$, no model is certified because missing mass $\bar\omega$ exceeds the observed gap).
  - Added independent-family robustness disclosure evaluating Gated Attention MIL (ABMIL) under the exact same 5 canonical patient-disjoint folds and UNI2-h features.

### 3. Experiment & Analysis Scripts
- **[NEW]** `soict_siteconfound/run_sensitivity_analyses.py`:
  - Implements continuous $Q_\lambda$ sweep across $\lambda \in [0, 1]$ for raw-TSS and institution resolutions across all 3 model pairs.
  - Implements decision-margin sweep $\delta \in \{0.0, 0.005, 0.01, 0.02, 0.05\}$.
  - Generates `fig_q_lambda_sensitivity.pdf`.
- **[MODIFIED]** `soict_siteconfound/train_named_mil.py`:
  - Added single-model selection (`--model ABMIL`).
  - Added fold checkpoint saving (`results/checkpoints/abmil_fold_{fold}.pt`).
  - Added checkpoint resume support to prevent re-running completed folds.
  - Added run configuration logging (`results/abmil_config.json`).
  - Saved complete patient OOF predictions (`results/abmil_patient_oof.csv`).

### 4. Generated Artifacts
- `soict_siteconfound/results/q_lambda_results.csv` (126 records)
- `soict_siteconfound/results/delta_sensitivity.csv` (20 records)
- `soict_siteconfound/figures/fig_q_lambda_sensitivity.pdf` & `manuscript/figures/fig_q_lambda_sensitivity.pdf`
- `soict_siteconfound/results/abmil_patient_oof.csv`
- `soict_siteconfound/results/metrics_named_mil.csv`
- `soict_siteconfound/results/checkpoints/abmil_fold_*.pt`

### 5. Review & Governance Deliverables
- `FINAL_5DAY_REPORT.md`: Comprehensive task, result, evidence, impact, and risk matrix.
- `FINAL_CLAIM_EVIDENCE_MATRIX.md`: Complete lineage from claim $\to$ script $\to$ input $\to$ output $\to$ manuscript.
- `FINAL_REVIEW.md`: Detailed reports from three adversarial reviewers (Stats/ML, CPath, Benchmarking) and evidence-backed resolutions.
- `FINAL_CHANGELOG.md`: This changelog.
