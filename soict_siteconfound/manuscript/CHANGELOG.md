# Revision log

## Major revisions

- Rewrote the abstract and introduction around the concrete patient-disjoint but support-incomplete counterexample.
- Reframed CABV as an operational, target-aware validation and certification protocol grounded in established positivity and partial-identification theory. Removed any implication that the generic pairwise envelope is a new theory.
- Reorganized the empirical narrative as simulation → metadata audit → frozen prediction audit → masked complete finite reference → slide reveal.
- Added an explicit comparison with patient-level splitting, site-held-out evaluation, observed-support standardization, overlap diagnostics, and partial identification.
- Kept the body to 12 SOICT/LNCS pages; references begin on page 13.

## Citation repairs

- Audited every citation occurrence and recorded the result in `CITATION_AUDIT.csv`.
- Replaced numeric/corrupted citation mapping with BibTeX keys and confirmed all 25 cited keys resolve.
- Removed 11 uncited bibliography entries from the main bibliography.
- Retained only metadata verified in the pre-existing primary-source audit; no missing author/title pairing was guessed.
- Recompiled with BibTeX and verified that the PDF contains no `[?]`, undefined citation, undefined reference, or duplicate-entry warning.

## Mathematical clarifications

- Restated Proposition 1, Corollary 1, Theorem 1, and Proposition 2 with their assumptions.
- Distinguished an outer envelope from a sharp identified set and stated endpoint attainability under a common completion.
- Clarified that an envelope crossing zero fails to support an ordering but does not prove both orderings are attainable.
- Defined the support-only plug-in envelope separately from the sampling-aware Clopper–Pearson construction and stated its independence assumptions.
- Stated why the five-fold TCGA analysis does not inherit the independent-unit confidence guarantee.
- Added the exact PathoROB primary estimand: patch correctness is averaged within slide, slides are equal-weighted within each center–label cell, and cells receive target weight `Q(c)`.
- Confirmed from code and frozen artifacts that Sections 7.2 and 7.3 use the same slide-equal finite-reference estimand and the same 0.053 Phikon–ResNet contrast. Patch-weighted accuracy is a sensitivity estimand and coincides in this reference because slides within a cell have equal patch counts.
- Restricted Proposition 2 to the actual finite-reference setting: one declared cell per slide, bounded slide utility, and equal reveal cost.

## Terminology changes

- Described TCGA TSS as an administrative collection identifier or site proxy, not a verified physical acquisition site.
- Made explicit that TSS-to-institution coarsening changes the target and estimand; it does not restore evidence for the finer target.
- Replaced ambiguous uses of “certified” with “support-certified,” “finite-reference,” or “sampling-aware” language as appropriate.
- Replaced “ground truth” with “complete finite-reference ordering” where relevant.
- Distinguished metadata-audit breadth, model-comparison breadth, same-registry audits, related ablations, and independent replication.

## Claims softened or strengthened

- Softened breadth and generalization claims for the shared-backbone TCGA ablations, DANTA-MIL same-registry audit, and single external model pair.
- Stated that CABV does not identify causal shortcuts, validate a deployment distribution, or maximize decision rate.
- Strengthened the interpretation of abstention: unresolved does not mean equivalence; it means the requested winner is unsupported by the benchmark under the declared target and margin.
- Added the direct answer to “why not report coverage?”: CABV maps missing mass to the actual pairwise contrast and decision margin.
- Kept the negative results visible: 84.3% abstention in simulation, all 427 masked cases unresolved initially, and 81.2% of difficult mass-greedy cases unresolved after ten slides.

## Tables and figures

- Made Table 5’s fixed target, slide-equal unit, and denominators explicit.
- Made Table 6’s fixed target, margin, mask/seed averaging, and AUWBC meaning explicit.
- Revised Figure 1’s caption to state inputs and outputs of the workflow.
- Revised Figure 2’s caption to identify the x-axis, certified-fraction y-axis, same masks/seeds, fixed target, and fixed margin.

## Validation

- `tectonic --keep-logs --keep-intermediates paper.tex`: compiled successfully.
- 38 targeted manuscript, table, decision-extension, and bound tests passed.
- Final PDF: 14 pages total; manuscript body and disclosure occupy pages 1–12, references pages 13–14.

