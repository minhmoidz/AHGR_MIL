# Reproducibility Archive Guide

**Manuscript:** Support-Aware Model Comparison in Multi-Site Pathology Benchmarks  
**Target Venue:** SOICT 2026 (Springer CCIS / LNCS)  
**Archive Scope:** Rebuilds reported tables, figures, target-sensitivity analyses, and decision audits from frozen artifacts; foundation-model pretraining (UNI, UNI2-h, Phikon) is outside the reproduction scope.

---

## 1. Directory Structure

```
soict_siteconfound/
├── environment/
│   ├── environment.yml                  # Conda environment definition
│   └── requirements.txt                 # Pinned pip requirements
├── scripts/
│   ├── reproduce_tables.sh              # Driver to rebuild all LaTeX tables
│   ├── reproduce_figures.sh             # Driver to rebuild Figures 1 and 2
│   └── reproduce_audits.sh              # Driver for metadata, OOF, and sensitivity audits
├── artifacts/
│   ├── frozen_predictions/              # Frozen OOF predictions (MIL-A, MIL-B, Mean-Logistic, Lookup)
│   ├── support_audits/                  # TCGA-Lung and TCGA-Kidney cell support matrices
│   ├── target_sensitivity/              # Continuous lambda grid and post-hoc target sensitivity JSONs
│   ├── pathorob_masking/                # Masked finite reference evaluations (427 masks)
│   └── slide_reveal/                    # 64,050 slide-reveal trajectory audit logs
├── outputs/
│   ├── tables/                          # Generated LaTeX tables (tab_prior_art.tex, tab_simulation.tex, etc.)
│   └── figures/                         # Generated PDF figures (fig_final_overview.pdf, fig_final_acquisition.pdf)
└── audits/
    ├── pathobench_audit_v2.csv          # 95-split audit of MahmoodLab/Patho-Bench
    └── citation_audit.csv               # Primary-source provenance verification records
```

---

## 2. Environment Setup

```bash
# Option A: Conda
conda env create -f environment.yml
conda activate soict_siteconfound

# Option B: Pip
pip install -r requirements.txt
```

---

## 3. Minimal Reproduction Commands

All commands execute from the repository root and read from frozen evaluation artifacts:

### 3.1 Rebuild Reported Tables
```bash
# Rebuild simulation, certificate, target sensitivity, TCGA OOF, and masking tables
python soict_siteconfound/build_tables.py
python soict_siteconfound/revision_v5/build_paper_tables_v5.py
```
- Rebuilds:
  - Table 1: Prior-art comparison table (`tab_prior_art.tex`)
  - Table 2: Controlled simulation results (`tab_simulation.tex`)
  - Table 3: Metadata certificates under uniform targets (`tab_certificate.tex`)
  - Table 4: Post-hoc target sensitivity (`tab_target_sensitivity`)
  - Table 5: Patient-level TCGA-Lung OOF results (`tab_consequence.tex`)
  - Table 6: Masked fixed-reference comparisons (`tab_final_masking.tex`)
  - Table 7: Ten-slide evidence acquisition replay (`tab_final_decision.tex`)

### 3.2 Rebuild Figures
```bash
# Rebuild Fig. 1 (certification frontier) and Fig. 2 (acquisition trajectories)
python soict_siteconfound/make_frontier_figure.py
python soict_siteconfound/generate_fig2.py
```
- Generates:
  - `soict_siteconfound/manuscript/figures/fig_certification_frontier.pdf`
  - `soict_siteconfound/manuscript/figures/fig_certification_frontier.png`
  - `soict_siteconfound/manuscript/figures/fig_final_acquisition.pdf`

### 3.3 Rebuild Audits and Sensitivity Analyses
```bash
# Run metadata audits and target sensitivity
python soict_siteconfound/audit_metadata.py
python soict_siteconfound/audit_danta_nsclc.py
python soict_siteconfound/audit_pathorob_metadata.py
python soict_siteconfound/audit_pathobench_readiness.py
python soict_siteconfound/target_q_sensitivity.py
python soict_siteconfound/target_q_pairwise_sensitivity.py
```

### 3.4 Rebuild Decision Extension / Slide Reveal Replay
```bash
# Run the 64,050 trajectory replay across all 427 masks and 30 seeds
python soict_siteconfound/decision_extension.py
```

---

## 4. Manuscript & Verification Compliance

To verify venue-compliance (12-page main-text limit, references beginning on page 13, zero undefined references):
```bash
pytest soict_siteconfound/test_paper_pdf_compliance.py
```
