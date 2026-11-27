# Final submission QA

## NATURAL EXTERNAL CASE

- suitable pre-existing case found: **NO**
- added to manuscript: **NO**
- new training performed: **NO**

**NO SUITABLE PRE-EXISTING NATURAL EXTERNAL CASE.**

The screened artifacts and exclusion reasons are recorded in
`NATURAL_CASE_QA.md`. In brief: PathoROB-Camelyon is naturally complete and
becomes incomplete only by masking; PathoROB TCGA 4x4 lacks two frozen model
prediction sets; DANTA-MIL reuses TCGA and has support-only artifacts;
TCGA-Kidney lacks a frozen two-model pair; and the audited Patho-Bench split
files lack the acquisition-domain field needed to define the CABV target.

## THEORY

- Theorem 1 valid: **YES**
- sharpness corollary valid: **YES**
- constrained envelope valid: **YES**
- gamma interpretation valid: **YES**
- width-optimal proposition valid under stated assumptions: **YES**

The detailed line-by-line proof audit is in `THEORY_AUDIT.md`. Common
completion, joint attainability, nonnegative weights, and the exact recovery of
the generic \([-1,1]\) envelope were all checked.

## FIGURE 1

- every plotted point artifact-derived: **YES**
- no eyeballed coordinates: **YES**
- labels readable: **YES**

The exact point table and calculations are in `FIGURE1_PROVENANCE.md`. The
figure is a one-panel vector PDF with no embedded title or raster image.

## NUMERICAL PROVENANCE

- every headline number traced: **YES**
- unresolved provenance items: **none among the requested headline values**

`NUMERICAL_PROVENANCE.md` identifies the generating artifact or deterministic
calculation for all requested TCGA, target-sensitivity, Brier, ABMIL,
seen/unseen, probe, calibration, PathoROB, and acquisition values.

## CITATIONS

- undefined citations: **0**
- citation-to-claim mismatches: **0 found**
- bibliography format valid: **YES**

All 31 bibliography keys are cited, all 31 cited keys exist, and `splncs04`
produces the alphabetically ordered reference list. Placeholder and undefined
reference searches return zero. See `CITATION_AUDIT.md`.

## SELF-CONTAINEDNESS

- essential supplementary dependencies: **0**
- width-optimal derivation in main: **YES**
- main empirical conclusions understandable from one PDF: **YES**

The main PDF contains the width equation, Proposition 3, exchange proof,
qualification, all five acquisition rows, and the headline mask/reveal
evidence. It contains no visible or active-source dependency on supplementary
material.

### Reproduction-claim audit

The actual project tree contains the scripts, frozen inputs, generated tables,
result CSV/JSON files, and hash manifests needed to verify:

- simulation tables;
- registry audits and target sensitivity;
- TCGA pairwise, Brier, and ABMIL envelopes;
- PathoROB masking summaries;
- Figure 1 coordinates;
- acquisition Figure 2 and its 64,050-trajectory verification record.

`REPRODUCIBILITY.md`, `build_tables.py`,
`target_q_pairwise_sensitivity.py`, `make_frontier_figure.py`, and the revision
manifests document the reconstruction paths. The checked source ZIP is a TeX
compilation bundle, not the frozen-result reproduction archive; the manuscript
does not call that ZIP an evidence archive. It does not say the project archive
is public, accompanying, or capable of retraining foundation models. The only
active archive wording says split-level audit records are retained in the
project reproducibility archive, which is true. Foundation-model training is
outside the claimed scope.

## WRITING AND NOVELTY

- CABV is framed as an operational pre-ranking protocol, not new
  partial-identification theory: **YES**
- causal correction or causal shortcut use claimed: **NO**
- “independent replication” used for related evidence: **NO**
- complete PathoROB ordering described as finite-reference, not population
  ground truth: **YES**
- acquisition optimality limited to width, equal slide cost, and a fixed finite
  reference: **YES**
- support certification distinguished from statistical significance: **YES**
- limitations on AUROC, independent validation, administrative site proxies,
  and unequal costs retained: **YES**

The final novelty position remains: CABV operationalizes overlap and partial
identification as a pre-ranking benchmark-validation protocol through declared
\(Q\), support auditing, missing-mass propagation, explicit
certification/abstention and slack, optional externally justified cell-wise
constraints, and finite-reference evidence acquisition.

## TARGET Q

- deployment-informed \(Q\), registry-preserving \(Q_{\rm obs}\), and balanced
  diagnostic/stress targets distinguished: **YES**
- manuscript states CABV audits the declared target but does not choose it:
  **YES**
- uniform target presented as automatic deployment prevalence: **NO**
- target-sensitivity analysis described as selecting the preferred target:
  **NO**

## ABSTRACT

- TCGA-Lung 946 patients supported in body/artifacts: **YES**
- raw-TSS \(\omega=0.500\) supported: **YES**
- institution \(\omega=0.171\) supported: **YES**
- six comparisons among four audited predictors unresolved: **YES**
- five-hidden-cell standardized reversal 21.0% supported: **YES**
- targeted retrospective acquisition resolves some comparisons: **YES**
- unsupported stronger claim introduced: **NO**

## LAYOUT

- no sentence split by float: **YES**
- no table before introduction: **YES**
- proposition/proof contiguous: **YES**
- main content <=12 pages: **YES**
- references begin page 13: **YES**

Rendered order is: complete introductory example, Figure 1, CABV framing;
simulation setup then Table 1; registry setup then Table 2; target definitions
then Table 3; model setup then Table 4; PathoROB setup/masking then Table 5;
width equation, Proposition 3 and proof, qualification, then Figure 2. Pages
1--12 were visually inspected at normal zoom. Main text and disclosure finish on
page 12; references occupy pages 13--15.

## SCIENTIFIC FREEZE

- existing numerical results changed: **NO**
- unsupported new claim added: **NO**
- fabricated experiment added: **NO**
- experiment definitions changed: **NO**
- theorem meaning changed: **NO**

## FINAL VERDICT

**READY FOR SUBMISSION**

No additional substantive edits are authorized after this verdict.
