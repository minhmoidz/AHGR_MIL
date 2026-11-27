# Final Pre-Submission Freeze Report: SOICT 2026

**Manuscript:** Support-Aware Model Comparison in Multi-Site Pathology Benchmarks  
**Author:** Tuan Minh Tran  
**Affiliation:** Posts and Telecommunications Institute of Technology, Hanoi, Vietnam  
**Target Venue:** SOICT 2026 (Springer CCIS / LNCS format)  
**Compilation Status:** Exit 0 (clean, no missing references or undefined labels)  
**Page Count:** Exactly 14 pages (12 pages body + 2 pages references)  
**Supplementary Page Count:** Exactly 7 pages  
**Test Suite:** 206/206 passed  

---

## 1. Audit & Verification Matrix

| Issue | Verification | Fix | Evidence / Artifact | Final Status |
|---|---|---|---|---|
| **UNI2-h Architecture & Provenance** | Verified against official Mahmood Lab repository and Hugging Face model card `MahmoodLab/UNI2-h`. Official architecture is ViT-H/14-reg8 (patch size 14, embed dim 1536, 24 heads, 8 register tokens). Pre-extracted features at 20$\times$ (0.5 $\mu$m/px). | Replaced `ViT-Giant/14` with `(\texttt{MahmoodLab/UNI2-h}; ViT-H/14-reg8)` in main text. Added exact model card URL, patch size, magnification, register token count, and frozen-feature provenance in Supplement. | Hugging Face model card `MahmoodLab/UNI2-h`; `supplementary_content.tex`: lines 141–143; `body_final.tex`: line 137 | **PASSED** |
| **Headline Numbers: TCGA-Lung & Kidney** | Verified patient and slide counts against raw clinical split files and feature files. | Main text confirmed: TCGA-Lung 946 patients (468 LUAD, 478 LUSC), 1,043 slides; TCGA-Kidney 894 patients, 924 slides, 55 raw TSS codes. | `results/lung_mean_features.npz`; `results/kidney_tss_support.csv` | **PASSED** |
| **Headline Numbers: Missing Mass $\omega$** | Verified raw TSS support and institution support values across registry and out-of-fold mixtures. | Confirmed: raw TSS uniform $\omega=0.500$ (Kidney coverage 0.333 $\implies \omega=0.667$), institution uniform $\omega=0.171$, OOF fold-mixture $\bar\omega=0.628$ (raw TSS) and $0.383$ (institution). | `results/lung_tss_support.csv`; `results/revision_target_q/target_summary.csv` | **PASSED** |
| **Headline Numbers: Table 3 Target-$Q$ Sensitivity** | Verified all 5 targets against `pairwise_target_sensitivity.csv` and `target_summary.csv`. | Registry $\omega$ and OOF $\bar\omega$ verified: $Q_{\rm obs}$ (0.000, 0.052), $Q_{0.5}$ (0.250, 0.340), $Q_{\rm sw}$ (0.500, 0.526), Uniform raw (0.500, 0.628), Uniform inst. (0.171, 0.383). All 3 pairs unresolved in every row. | `results/revision_target_q/pairwise_target_sensitivity.csv` | **PASSED** |
| **Headline Numbers: Seen vs Unseen Subsets** | Verified patient counts and accuracy drop for seen vs unseen TSS codes. | Confirmed: 713 seen patients (acc 0.937), 233 unseen patients (acc 0.811). Probe balanced accuracy: 0.915 (LUAD), 0.901 (LUSC). | `results/oof_seen_unseen_summary.csv`; `results/site_probe_summary.json` | **PASSED** |
| **Headline Numbers: PathoROB Masking & Slide Reveal** | Verified finite-reference stress test and slide acquisition replay. | Confirmed: 427 masks total; 53/252 masks (21.0%) reversed under standardization; CABV abstains 100% (427/427). Slide reveal: 64,050 trajectories; at budget 10, Mass-greedy certifies 18.8% (AUWBC 0.2486) vs Missing-first 13.2% (AUWBC 0.2847). | `results/tab_final_masking.tex`; `results/decision_extension/curves.csv`; `results/tab_final_decision.tex` | **PASSED** |
| **Notation & Terminology** | Checked definitions of $Q_{\rm obs}, Q_{\rm sw}, Q_{0.5}, Q_{\rm unif}$, $\omega$ (missing target mass), $\bar\omega$ (OOF mixture), $W_b$ (finite-reference unrevealed width). Checked that $W_b$ is not equated with $\omega$. | Refined Fig. 1 caption to: *"Acquiring additional target evidence narrows the support envelope and can move an unresolved comparison into a certified region."* Ensured Unresolved, Certified, and non-dominated are used consistently. | `body_final.tex`: lines 17, 108, 192–198, 237–238 | **PASSED** |
| **Table 3 Presentation** | Checked caption claim vs table display. | Caption explicitly states MIL-A--MIL-B is shown for compactness and that all three comparisons are unresolved, leaving all three models non-dominated. Added explanation of $Q_{\rm obs}$ registry $\omega=0$ vs OOF $\bar\omega > 0$. | `body_final.tex`: lines 110–126 | **PASSED** |
| **Discussion Structure & Positioning** | Checked 3-paragraph structure: (1) what CABV establishes; (2) boundaries and limits; (3) future extensions. | Verified: CABV framed as an operational support-certification layer, not a decision-rate optimizer. Highlights $|\widehat\Delta_{\mathcal O}| > \omega + \delta$. Boundaries stated without self-destruction. | `body_final.tex`: lines 236–248 | **PASSED** |
| **Model Diversity Framing** | Checked that no untested baseline was hastily added. | TCGA comparison framed as a support-audit case study rather than a broad MIL architecture ranking; replication across independent families noted as next step. | `body_final.tex`: line 137 | **PASSED** |
| **Citation Audit (25 References)** | Verified all 25 entries in `references.bib` against official DOIs, arXiv records, and publisher pages. Verified order of appearance formatting (`splncs04-unsrt.bst`). | All 25 citations resolve cleanly in order `[1]–[25]`. No missing keys, no `[?]` markers. Exact source types used (journal articles, arXiv preprints, official software repos). | `paper.bbl`; `references.bib`; `splncs04-unsrt.bst` | **PASSED** |
| **Layout & Build Audit** | Verified compiled PDF layout, equation formatting, table/figure placement, zoom readability, and page limits. | Main text + Disclosure ends on Page 12. References occupy Pages 13–14. Figure 1 (3-panel workflow) at bottom of Page 2. Table 6 at top of Page 11. Figure 2 at top of Page 12 with 2-line y-axis label. | `paper.pdf`; `soict2026_paper.pdf`; `test_paper_pdf_compliance.py` | **PASSED** |

---

## 2. Adversarial Reviewer Check

- **Factual claims:** All claims match experimental data and published literature.
- **Theorems & Proofs:** Proposition 1 and Proposition 2 proofs are verified and mathematically sound.
- **Novelty claims:** CABV is explicitly introduced as an operational benchmark validation layer applying classical positivity/overlap and partial-identification bounds; no claim of new bounding theory.
- **Numerical consistency:** 100% consistency across Abstract, Introduction, Tables 1–6, Figures 1–2, Discussion, and Supplement.
- **Reproducibility:** Frozen aggregate artifacts, replay scripts, and manifests are self-contained in the submission package.

---

## 3. Final Submission Verdict

READY TO SUBMIT
