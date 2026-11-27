# Figure 1 provenance

## Definition

Figure 1 plots the certification rule at the frozen margin
\(\delta=0.01\). Its horizontal coordinate is unsupported target mass
\(\omega\), its vertical coordinate is
\(|\widehat\Delta_{\mathcal O}|\), and

\[
\gamma=|\widehat\Delta_{\mathcal O}|-\omega-0.01.
\]

Thus \(\gamma\) is signed **vertical** slack in these coordinates, not
Euclidean distance. Positive values are certified; zero or negative values are
unresolved.

## Exact plotted points

| Label | \(\omega\) | \(|\widehat\Delta_{\mathcal O}|\) | \(\delta\) | \(\gamma\) | Artifact and calculation |
|---|---:|---:|---:|---:|---|
| TCGA raw TSS fold mixture | 0.6279380674045516 | 0.0012901036992412453 | 0.01 | -0.6366479637053103547 | `results/revision_target_q/pairwise_target_sensitivity.csv`, `Q_uniform_raw`, MIL-A versus MIL-B: `fold_mixture_missing_mass` and absolute `observed_contribution` |
| TCGA institution fold mixture | 0.3829216727685247 | 0.002139684184107429 | 0.01 | -0.390781988584417271 | Same artifact, `Q_uniform_institution`, MIL-A versus MIL-B |
| PathoROB complete reference | 0 | 0.053372581536760645 | 0.01 | 0.043372581536760645 | `results/pilot_camelyon_mask_audit.csv`: absolute `oracle_truth` |
| PathoROB mask \(k=1\), `CWZ_0` | 0.1 | 0.052626312880044235 | 0.01 | -0.057373687119955765 | Same artifact, named mask: \(|(\texttt{sa_lower}+\texttt{sa_upper})/2|\) |
| PathoROB mask \(k=2\), `CWZ_0|CWZ_1` | 0.2 | 0.007373687119955785 | 0.01 | -0.202626312880044215 | Same calculation on the named mask |
| PathoROB mask \(k=3\), `CWZ_0|CWZ_1|LPON_0` | 0.30000000000000004 | 0.00787119955776673 | 0.01 | -0.30212880044223331 | Same calculation on the named mask |
| PathoROB mask \(k=5\), `CWZ_0|CWZ_1|LPON_0|LPON_1|RST_0` | 0.5 | 0.006777777777777785 | 0.01 | -0.503222222222222215 | Same calculation on the named mask |

All seven arithmetic checks reproduce
\(\gamma=|\widehat\Delta_{\mathcal O}|-\omega-\delta\). The TCGA points use
fold-mixture quantities, not registry missing mass. No coordinate was read from
the rendered plot.

## Rendering audit

- Generator: `make_frontier_figure.py`.
- Vector output: `figures/fig_certification_frontier.pdf`.
- Preview: `figures/fig_certification_frontier.png`.
- The PDF has a white background, a single axes panel, no embedded title,
  dashboard element, gradient, icon, or raster image.
- `pdfimages -list` reports no embedded raster object in the vector PDF.
- Figure PDF SHA-256:
  `6e16df77601cc031079f1820b7143de08772179a6755221f3f7425033da4ddd9`.
- PNG SHA-256:
  `6697e5ee8580d8da72c5461c2e587223143958bc6170b931de0613296478943c`.
- TCGA artifact SHA-256:
  `545fb24a6db469689f4b99014e59e1d208c25c856f70fffe5b659edade3da5a8`.
- PathoROB mask artifact SHA-256:
  `07fb8e178811b294944acab2157fd7a3a62e29185de63efc6893b7ae1614fc9e`.

**Verdict:** every plotted point is exactly artifact-derived; no eyeballed
coordinate remains.
