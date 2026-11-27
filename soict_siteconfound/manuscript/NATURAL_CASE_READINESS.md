# Natural External Case Readiness Protocol

This protocol defines when a future cohort is ready for a CABV natural-support
audit. It does not authorize data collection, model training, or retrospective
selection of a favorable cohort.

## Eligibility gate

A cohort is eligible only when all of the following frozen artifacts are
available:

1. A stable evaluation-unit identifier and an explicit evaluation-unit
   definition (for example, patient or slide).
2. A real acquisition-site or center field, with its source and any mapping or
   normalization documented. Administrative codes must not be relabeled as
   verified physical sites.
3. A reference label for every evaluation unit.
4. Frozen predictions from at least two models on exactly the same units.
5. A declared target-cell universe and target distribution $Q$, justified
   before pairwise outcomes are inspected.
6. A naturally occurring site--label support matrix. Induced masking does not
   qualify as a natural-support case.
7. Cohort provenance sufficient to determine reuse. A case may be called
   independent only if both its data source and evaluation construction differ
   from the TCGA analyses; otherwise it is an additional natural-support case
   study.

If any item is absent, the audit stops with the missing requirement recorded.

## Predetermined selection rule

If multiple eligible cohorts already exist, report all of them or select by a
rule fixed before computing CABV outcomes (for example, the first eligible
cohort in the repository manifest). Do not search many cohorts and retain only
a favorable result.

## Required validation

- Verify a one-to-one join across unit ID, site, label, and every model's
  prediction.
- Record excluded or duplicated units and resolve them before computation.
- Freeze the site mapping, target universe, $Q$, model pair, utility, and margin
  $\delta$.
- Verify $Q(c)\geq0$ and $\sum_c Q(c)=1$.
- Distinguish registry support from fold-specific support. If folds are used,
  report fold-mixture quantities with their exact weighting rule.
- Preserve source checksums and the script/configuration used for the audit.

## Required output schema

For each model pair, report:

| Field | Definition |
|---|---|
| cohort and evaluation unit | data source, construction, and unit of analysis |
| sites and labels | declared target-cell axes and mappings |
| target $Q$ | complete cell weights and justification |
| empirical support | observed target-positive cells |
| $\omega$ | missing target mass |
| $\widehat\Delta_{\mathcal O}$ | observed target contribution |
| CABV envelope | $[\widehat\Delta_{\mathcal O}-\omega,\widehat\Delta_{\mathcal O}+\omega]$, unless separately defended valid cell-wise bounds are used |
| $\gamma$ | $|\widehat\Delta_{\mathcal O}|-\omega-\delta$ |
| decision | `Certified` iff $\gamma>0$; otherwise `Unresolved` |
| pooled contrast | same units and utility, when meaningful |
| observed-support standardized contrast | explicitly renormalized over observed target cells, when meaningful |
| provenance | artifact paths, hashes, join audit, and code version |

`Unresolved` must be described as insufficient support for the requested
comparison, never as evidence that the models are equivalent. Pooled and
observed-support standardized contrasts answer different targets and must not
be presented as substitutes for the CABV result.
