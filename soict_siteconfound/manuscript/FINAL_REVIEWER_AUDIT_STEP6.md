# Final Reviewer-Style Audit

Date: 2026-09-23

## Outcome

**Ready for submission within the present evidence scope.** The upgrade improves
the paper's framing and visual explanation without changing Theorem 1,
experiments, or reported numerical results. The remaining limitations are
scientific scope limitations, not hidden formatting or arithmetic failures.

## Claim--evidence alignment

- The abstract and introduction lead with the benchmark-support question and
  declare the target $Q$ and unsupported mass $\omega$.
- `Unresolved` is explicitly defined as insufficient support for the requested
  comparison, not model equivalence.
- Missing-support uncertainty is distinguished from sampling uncertainty in
  both the introduction and discussion.
- CABV is not described as causal transport, domain adaptation, imputation, or
  learned extrapolation.
- The sharpness result is framed as a completeness property under joint
  attainability, not as novel partial-identification theory.
- Cell-wise bounds are required to hold for every common completion; the text
  does not infer them from observed-support reweighting.
- The TCGA analysis is a support-audit case study. DANTA-MIL is identified as
  registry reuse rather than independent replication.

## Mathematical audit

- Theorem 1 is unchanged.
- The sharpness corollary requires joint attainability of the full product set
  of missing-cell contrasts under a common completion.
- With nonnegative $Q(c)$ and
  $\omega=\sum_{c\notin\mathcal O}Q(c)$, the weighted Minkowski sum is exactly
  $[-\omega,\omega]$, so all interior values are attainable.
- Proposition 2 assumes valid bounds $\ell_c\le d_c(K)\le u_c$ for every
  $K\in\mathcal C$ and recovers Theorem 1 at
  $(\ell_c,u_c)=(-1,1)$.

## Quantity and figure audit

- Registry $\omega$ and fold-mixture $\bar\omega$ remain distinct.
- Fig. 1 uses fold-mixture TCGA quantities and says so in its caption.
- Every point is reconstructed from a frozen artifact; exact values and source
  hashes are recorded in `FRONTIER_QA.md`.
- The PathoROB complete point uses $\omega=0$ and
  $|\widehat\Delta_{\mathcal O}|=0.0533725815\ldots$, hence
  $\gamma=0.0433725815\ldots>0$ at $\delta=0.01$.
- Regeneration reproduces all seven coordinates. `pdfimages -list` reports no
  embedded raster image in the figure PDF.

## Layout and reproducibility audit

- Fig. 1 replaces the former workflow figure and appears on page 2.
- Main content, conclusion, and disclosure end on page 12; references begin on
  page 13.
- No global font or margin was reduced.
- The main build has no overfull-box warnings. Two underfull warnings remain and
  do not clip content.
- Supplementary material records frontier coordinates and artifact paths; the
  reproduction guide invokes the correct frontier generator.
- `NATURAL_CASE_READINESS.md` fixes the eligibility gate, selection rule,
  validation checks, independence language, and output schema for a future
  natural-support case.

## Verification

```bash
rtk tectonic paper.tex
rtk tectonic supplementary.tex
rtk pytest -q ../test_paper_pdf_compliance.py ../test_revision_v5_paper_tables.py
```

Result: **4 passed** for the main PDF/table compliance suite. The supplementary
PDF compiles; its only overfull warning is a pre-existing 1.61 pt table warning
outside the new provenance section.

## Deliberate non-inclusion

No natural external case was added because the repository contains no eligible
cohort with real natural incomplete support and at least two frozen model
prediction sets. This avoids presenting induced masking or TCGA reuse as
independent evidence.
