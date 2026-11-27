# CABV Certification-Frontier QA

## Scope

The figure uses the paper's margin \(\delta=0.01\) and plots only quantities
reconstructed from frozen artifacts. The vertical coordinate is
\(|\widehat\Delta_{\mathcal O}|\), and
\(\gamma=|\widehat\Delta_{\mathcal O}|-\omega-\delta\) is a signed **vertical**
slack in these coordinates, not a Euclidean distance.

## Point provenance

| Point | \(\omega\) | \(|\widehat\Delta_{\mathcal O}|\) | \(\delta\) | \(\gamma\) | Source artifact / calculation |
|---|---:|---:|---:|---:|---|
| TCGA raw TSS, MIL-A vs MIL-B (fold mixture) | 0.6279380674045516 | 0.0012901036992412453 | 0.01 | -0.6366479637053103547 | `results/revision_target_q/pairwise_target_sensitivity.csv`, row `Q_uniform_raw`: `fold_mixture_missing_mass`; absolute `observed_contribution` |
| TCGA institution, MIL-A vs MIL-B (fold mixture) | 0.3829216727685247 | 0.002139684184107429 | 0.01 | -0.390781988584417271 | Same artifact, row `Q_uniform_institution`: `fold_mixture_missing_mass`; absolute `observed_contribution` |
| PathoROB complete reference | 0 | 0.053372581536760645 | 0.01 | 0.043372581536760645 | `results/pilot_camelyon_mask_audit.csv`: absolute `oracle_truth`; reported as 0.053 in the manuscript |
| PathoROB mask \(k=1\), `CWZ_0` | 0.1 | 0.052626312880044235 | 0.01 | -0.057373687119955765 | Same artifact, first `mask_size=1` row: \(|(\texttt{sa_lower}+\texttt{sa_upper})/2|\) |
| PathoROB mask \(k=2\), `CWZ_0\|CWZ_1` | 0.2 | 0.007373687119955785 | 0.01 | -0.202626312880044215 | Same artifact, first `mask_size=2` row; midpoint calculation above |
| PathoROB mask \(k=3\), `CWZ_0\|CWZ_1\|LPON_0` | 0.30000000000000004 | 0.00787119955776673 | 0.01 | -0.30212880044223331 | Same artifact, first `mask_size=3` row; midpoint calculation above |
| PathoROB mask \(k=5\), `CWZ_0\|CWZ_1\|LPON_0\|LPON_1\|RST_0` | 0.5 | 0.006777777777777785 | 0.01 | -0.503222222222222215 | Same artifact, first `mask_size=5` row; midpoint calculation above |

## Audit checks

- For every row, the displayed value satisfies
  \(\gamma=|\widehat\Delta_{\mathcal O}|-\omega-0.01\).
- The complete PathoROB point has \(\omega=0\) and a frozen contrast
  0.0533725815 (0.053 at manuscript precision), hence \(\gamma>0\) and is
  certified.
- Both TCGA points use the **fold-mixture** missing mass and observed
  contribution from the same pairwise artifact. Registry \(\omega\) is not
  substituted for \(\bar\omega\).
- All four selected masked PathoROB rows have \(\gamma<0\), matching their
  frozen `UNRESOLVED` decision.
- The build script checks that each masked interval has half-width \(\omega\)
  and reconstructs its center from the stored lower and upper endpoints.
- ABMIL was omitted because no frozen artifact in the manuscript pipeline
  supplies the required pairwise \((\bar\omega,\widehat\Delta_{\mathcal O})\)
  under this exact certification estimand.

## Figure output

`make_frontier_figure.py` produces a one-panel, white-background vector PDF and
a 300-dpi PNG preview. It uses flat grayscale fill, standard markers, and no
decorative or raster-generated artwork.

- `pdfimages -list` reports no embedded raster image in the figure PDF.
- Figure PDF SHA-256:
`6e16df77601cc031079f1820b7143de08772179a6755221f3f7425033da4ddd9`.
- PNG SHA-256:
`6697e5ee8580d8da72c5461c2e587223143958bc6170b931de0613296478943c`.
- Frozen source SHA-256 values are
  `545fb24a6db469689f4b99014e59e1d208c25c856f70fffe5b659edade3da5a8`
  for the TCGA target-sensitivity artifact and
  `07fb8e178811b294944acab2157fd7a3a62e29185de63efc6893b7ae1614fc9e`
  for the PathoROB mask audit.

## Historical placement trial (superseded)

- An in-text float immediately after the definition of \(\gamma\) pushed
  discussion and disclosure material beyond page 12.
- A bottom-only float passed the page-content tests only by being deferred
  until after the references, which is not an acceptable placement.
- Consequently, the figure is not included in `paper.tex`. This follows the
  explicit page-budget instruction to omit it rather than shrink global fonts
  or margins.
- `frontier_figure.tex` contains the include-ready figure and required caption
  for a version without the 12-page constraint.
- The final manuscript build passes all four PDF/table compliance tests, has
  disclosure on page 12 and references beginning on page 13, and reports no
  overfull-box warning.

## Current placement audit

The earlier trial treated the frontier as an additional float. The final
version instead replaces the lower-value workflow graphic with a wider,
shallower vector panel at `0.58\textwidth`. It appears as Fig. 1 on page 2,
before the references. No global font or margin changed. The final build passes
all four compliance tests, keeps disclosure on page 12, begins references on
page 13, and reports no overfull-box warning.
