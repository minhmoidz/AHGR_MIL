# Final Layout and Figure QA

Manuscript: **Support-Aware Model Comparison in Multi-Site Pathology Benchmarks**  
Audit date: 2026-09-23

## Final verdict

**READY FOR HOSTILE REVIEW**

The scientific results were treated as frozen. No experiment, target-sensitivity
result, CABV term, citation, or reported numerical value was changed. Theorem 1,
Corollary 2, and Proposition 2 retain their meanings.

## Figure 1

- Does not split a sentence: **YES**. The complete two-site/two-label example,
  including `omega=0.50`, observed contribution `0.05`, envelope
  `[-0.45,0.55]`, and the non-certification interpretation, precedes the figure.
- No embedded title: **YES**.
- Scientific/vector appearance: **YES**. One axes panel, white background,
  neutral unresolved-region fill, black boundary, three grayscale-readable
  marker types, no cards/icons/gradients/shadows.
- Readable at normal zoom: **YES**. The final panel is placed at
  `0.66\textwidth`; direct point labels were removed to avoid collisions and a
  compact legend identifies the point classes.
- Plotted points sourced from exact artifacts: **YES**.
- `pdfimages -list` reports no embedded raster objects in the figure PDF.
- Vector PDF SHA-256:
  `6e16df77601cc031079f1820b7143de08772179a6755221f3f7425033da4ddd9`.
- PNG preview SHA-256:
  `6697e5ee8580d8da72c5461c2e587223143958bc6170b931de0613296478943c`.

### Point provenance

| Point | omega | abs(Delta_hat_O) | gamma at delta=0.01 | Frozen source |
|---|---:|---:|---:|---|
| TCGA raw TSS, fold mixture | 0.6279380674045516 | 0.0012901036992412453 | -0.6366479637053103547 | `results/revision_target_q/pairwise_target_sensitivity.csv` |
| TCGA institution, fold mixture | 0.3829216727685247 | 0.002139684184107429 | -0.390781988584417271 | same artifact |
| PathoROB complete | 0 | 0.053372581536760645 | 0.043372581536760645 | `results/pilot_camelyon_mask_audit.csv` |
| PathoROB mask k=1 | 0.1 | 0.052626312880044235 | -0.057373687119955765 | same artifact |
| PathoROB mask k=2 | 0.2 | 0.007373687119955785 | -0.202626312880044215 | same artifact |
| PathoROB mask k=3 | 0.30000000000000004 | 0.00787119955776673 | -0.30212880044223331 | same artifact |
| PathoROB mask k=5 | 0.5 | 0.006777777777777785 | -0.503222222222222215 | same artifact |

For every row, `gamma = abs(Delta_hat_O) - omega - 0.01`.

## Self-containedness

- No essential supplementary dependency: **YES**.
- Search of the abstract, main body, and theory sources for `supplementary`,
  `supplement`, `full derivation`, `policy table`, and `curves are`: **zero
  matches**.
- The prior-art supplementary pointer was removed; the main-text related-work
  prose remains. The compact comparison table was not added because restoring
  the acquisition result while retaining readable tables exhausted the page
  budget.
- Width-optimal proposition in main: **YES** (Proposition 3).
- Proof in main: **YES** (exchange argument immediately after Proposition 3).
- Mandatory qualification that width optimality need not imply earliest
  certification: **YES**.
- Acquisition quantitative results in main: **YES**. Figure 2 shows all five
  AUWBC values and budget-ten certification rates; the text retains 64,050
  trajectories, 18.8%, 13.2%, and 81.2% unresolved for five-cell masks.
- Figure 2 is a vector, artifact-derived slide-reveal curve with no decorative
  or synthetic content.

## Float and source/render order

- Introduction example -> Figure 1 -> CABV introduction/contributions: **YES**.
- Sec. 5.1 setup -> Table 1 -> interpretation: **YES**.
- Sec. 6.1 registry prose -> Table 2: **YES**.
- Sec. 6.2 target definitions -> Table 3 -> sensitivity prose: **YES**.
- Sec. 7.1 model prose -> Table 4: **YES**.
- Sec. 7.2 heading -> complete-reference setup -> masking setup -> Table 5 ->
  interpretation: **YES**.
- Sec. 7.3 heading/setup -> width equation -> Proposition 3 -> proof ->
  qualification -> Figure 2 and quantitative caption: **YES**.
- Table 5 after Sec. 7.2 setup: **YES**.
- No table before its first introduction: **YES**.
- No float splits a sentence: **YES**.
- No proposition/proof split by a figure or table: **YES**.

## Page-by-page visual inspection

Pages 1--12 were rendered to PNG and inspected individually.

- Pages 1--2: example paragraph completes before Figure 1; labels and legend
  are legible; no title is embedded in the panel.
- Pages 3--5: theory sequence and equations are intact; Corollary 2 and the
  constrained envelope remain present and readable.
- Pages 6--7: Table 1 follows its setup and precedes interpretation.
- Pages 8--10: Tables 2--4 follow their introductions and remain readable.
- Page 11: Sec. 7.2 setup precedes Table 5; the 53/252 interpretation follows.
- Page 12: width equation, Proposition 3, proof, qualification, Figure 2,
  acquisition results, discussion, conclusion, and disclosure all fit without
  clipping.

## Format

- Main content <= 12 pages: **YES**.
- References begin page 13: **YES** (`p13_first = References`).
- No tiny unreadable table: **YES**.
- No overfull box warning: **YES**. Remaining warnings are underfull boxes or
  vboxes and do not clip or overlap content.
- Global font and margins changed: **NO**.

## Scientific freeze

- Existing numbers changed: **NO**.
- Experiment definitions changed: **NO**.
- Theorem meaning changed: **NO**.
- New experiments or claims added: **NO**.

## Automated verification

```bash
rtk tectonic paper.tex
rtk pytest -q ../test_paper_pdf_compliance.py ../test_revision_v5_paper_tables.py
```

Result: **4 passed**.
