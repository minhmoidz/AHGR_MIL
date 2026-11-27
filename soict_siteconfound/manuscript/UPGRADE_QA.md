# TARGETED ACCEPTANCE-UPGRADE QA REPORT

**Manuscript:** Support-Aware Model Comparison in Multi-Site Pathology Benchmarks  
**Target Venue:** SOICT 2026 (Springer CCIS / LNCS)  
**Date:** September 22, 2026  

---

## 1. Upgrade Verification Checklist

### PRIOR ART
- comparison table added: YES (Table 1 in Section 2, `tab_prior_art.tex`)
- every table cell source-verified: YES (checked against D'Amour et al., Petersen et al., Jalaldoust et al., Mishra & Liu, and CABV definitions)
- no superiority ranking introduced: YES (neutral, factual categorization using descriptive terms like "indirect", "diagnostic", "performance estimate")

### TARGET Q
- target-declaration protocol added: YES (Section 4: distinguishes deployment-informed, registry-preserving $Q_{\rm obs}$, and diagnostic stress-test targets)
- Q not presented as automatically selected by CABV: YES (explicitly stated: "CABV does not select a scientifically correct target; it audits whether the available benchmark supports the declared target")

### CERTIFICATION SLACK
- gamma defined: YES (Section 3.3, Eq. 4: $\gamma = |\widehat\Delta_{\mathcal O}| - \omega - \delta$)
- gamma described only as descriptive boundary distance: YES ("Positive $\gamma$ indicates that the support-only envelope clears the declared margin; non-positive $\gamma$ quantifies the remaining distance to that boundary")
- no acquisition-budget claim made from gamma: YES ("Because newly revealed outcomes can also shift the envelope center, $-\gamma$ is not the minimum acquisition budget required for certification")

### REPRODUCIBILITY
- real archive inspected: YES (`soict2026_reproducibility.zip`, `soict_siteconfound/` scripts and frozen artifacts inspected)
- public URL exists: NO (private/local review state maintained; no invented public URLs)
- archive claims match actual contents: YES (`REPRODUCIBILITY_README.md` documents exact commands and frozen artifact locations)
- frozen-artifact reproduction scope stated correctly: YES (explicitly states reproduction of tables, figures, audits from frozen artifacts; excludes foundation-model pretraining)

### FORMAT
- main content <= 12 pages: YES (main text concludes on page 12)
- references begin page 13: YES (References begin at top of page 13, spanning to page 15)
- no figure/table regression: YES (Figures 1 and 2 intact; all 7 tables complete and unclipped; `pytest soict_siteconfound/test_paper_pdf_compliance.py` passed)

### SCIENTIFIC FREEZE
- existing experimental numbers changed: NO
- theorem content changed: NO
- experiments added: NO

---

## 2. Adversarial Review Check: Answers to Reviewer Criticisms

### 1. “CABV is just a trivial bound.”
- **Answer:** Section 1 (paragraph 3) and Section 3.1--3.3 (Proposition 1, Theorem 1) explicitly disclaim theoretical novelty in partial-identification math, clarifying that CABV is an *operational pre-ranking benchmark validation layer*. Section 5.1 (Table 2) demonstrates that without this bound, standard pooled rankings reverse the true Monte Carlo winner in up to 34% of trials under confounding, while CABV limits regret and prevents declaring false winners. Furthermore, Section 3.2 (Corollary 1) and Section 7.1 show how predictor-specific structure (e.g., site-only lookups) tightens generic bounds.

### 2. “The authors arbitrarily choose Q.”
- **Answer:** Section 4 (paragraph 2) and Section 6 (Table 4) directly refute this:
  - Section 4 articulates the three-case target declaration protocol: (i) deployment-informed targets, (ii) registry-preserving $Q_{\rm obs}$, and (iii) diagnostic stress targets ($Q_{\rm unif}$).
  - Section 6 conducts continuous post-hoc target sensitivity along $Q_\lambda = (1-\lambda)Q_{\rm obs} + \lambda Q_{\rm unif}$ across both raw-TSS and institution resolutions, proving that unresolved comparisons are robust across the continuous continuum of targets, not an artifact of an isolated uniform choice.

### 3. “Overlap diagnostics already solve this.”
- **Answer:** Section 2 (paragraph 3 and Table 1) and Section 5.2 delineate this:
  - Overlap diagnostics report sample sparsity or covariate distribution overlap, but they do not map missing mass into a decision rule for model comparison.
  - Section 5.2 and Section 7.2 prove that low coverage is a dataset property, whereas CABV's pairwise envelope determines whether missing support can alter the requested winner: complete support can exist even with sparse cells (Table 3), while incomplete support does not preclude certification if the observed gap $|\widehat\Delta_{\mathcal O}|$ is large enough.

### 4. “Partial transportability already does this.”
- **Answer:** Section 2 (paragraph 3 and Table 1) explicitly compares CABV to Jalaldoust et al. (NeurIPS 2024):
  - Partial transportability bounds single-model classifier error in unobserved target domains under structural causal models (SCMs) and selection diagrams.
  - In contrast, CABV addresses pre-ranking benchmark validation under an evaluator-declared discrete site--label target $Q$, requiring *neither* a causal transport graph nor structural assumptions relating domains.

### 5. “ODD already estimates performance under poor overlap.”
- **Answer:** Section 2 (paragraph 3 and Table 1) compares CABV to Mishra & Liu (UAI 2025):
  - ODD trains a domain discriminator to estimate continuous target performance via overlap-aware disagreement.
  - CABV directly propagates unsupported target mass into deterministic pairwise ranking envelopes and an explicit Certified/Unresolved decision rule, without learning a domain classifier or fitting a density estimator.

### 6. “CABV abstains too often to be useful.”
- **Answer:** Section 5.1 (Table 2), Section 7.2 (Table 6), and Section 7.4 (Table 7 and Figure 2):
  - Section 5.1 shows that abstention prevents wrong-winner declarations, incurring lower regret than forcing an unsupportable choice.
  - Section 5.2 (Table 3) shows CABV certifies complete-support designs (e.g., PathoROB balanced designs) rather than universally rejecting multi-site benchmarks.
  - Section 7.4 demonstrates that unresolved status is actionable: revealing just 10 slides under a width-optimal reveal order resolves and certifies 18.8% of masked comparisons and ~96% of three-cell masks.

### 7. “The reproduction claim is unverifiable.”
- **Answer:** Section 8 (Discussion), [REPRODUCIBILITY_README.md](file:///home/minhtt/Gmmamba_ours/REPRODUCIBILITY_README.md), and [soict2026_reproducibility.zip](file:///home/minhtt/Gmmamba_ours/soict2026_reproducibility.zip):
  - The manuscript explicitly scopes reproduction to rebuilding reported tables, figures, target-sensitivity analyses, and decision audits from frozen artifacts, stating that foundation-model pretraining is excluded.
  - All driver scripts (`build_tables.py`, `make_figures.py`, `decision_extension.py`, etc.) and frozen evaluation artifacts are packaged and verified locally.

---

## 3. Final Verdict

**FINAL REVIEWER-RESISTANCE VERDICT:**
**IMPROVED**
