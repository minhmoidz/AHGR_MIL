# SOICT paper blueprint

## Central claim

Patient-disjoint evaluation is necessary but insufficient for TCGA subtype
benchmarks when acquisition site and label have no support overlap. In the
audited Lung and Kidney tasks, site-standardized diagnostic performance is not
empirically supported by the benchmark alone. Modern foundation embeddings retain
strong site information, and existing MIL models show a sizeable unseen-site
generalization gap without a corresponding confidence decrease.

This is an audit and measurement claim, not a causal claim that TSS alone
explains every model decision.

## Contributions

1. A support-based definition of site--label target-positivity failure, separated
   from patient leakage and ordinary domain shift.
2. CABV, a machine-readable validator for patient overlap, site overlap,
   degenerate within-site evaluation and absent cross-label site support.
3. A metadata-only adversary on two TCGA subtype tasks.
4. A patient-grouped linear probe demonstrating site information in UNI2-h
   slide representations, with patient-level permutation controls.
5. An OOF audit showing lower accuracy but unchanged confidence on unseen TSS.

## Recommended paper structure

1. Introduction: patient-disjoint does not imply site-independent.
2. Related work: TCGA site signatures, shortcut learning, pathology foundation
   models, domain generalization and benchmark auditing.
3. Formal setup: support graph between site and label; positivity cases;
   valid and invalid estimands.
4. CABV method and reporting schema.
5. Experiments: E0 metadata, E1 feature probe, E2 OOF attribution, sensitivity.
6. Discussion: what can and cannot be concluded without external cohorts.

## Headline tables and figures

- Table 1: task support, patients, sites, pure sites, metadata-only performance.
- Table 2: UNI2-h TSS probe versus permutation baseline.
- Table 3: HIER/IER seen--unseen accuracy and confidence differences.
- Figure 1: site-by-label support matrices.
- Figure 2: feature-probe balanced accuracy versus null.
- Figure 3: patient-bootstrap unseen-site accuracy gaps.

## Mandatory sensitivity analyses

- Minimum site support thresholds 5, 10 and 20 patients.
- Mean embedding normalization on/off or fixed preprocessing justification.
- At least 100 patient-level label permutations for the final paper.
- Patient-level aggregation as a sensitivity check for multi-slide patients.
- Per-fold support and performance, not pooled metrics alone.

## Claims to avoid

- Do not claim discovery of site signatures.
- Do not call unseen-TSS performance external validation.
- Do not claim the MIL model causally uses TSS based only on association.
- Do not report within-site AUROC for one-class sites.
- Do not reuse ATC tables, slide counts or method claims.

## Remaining blocker

Clinical/external generalization cannot be established without a genuinely
external cohort such as CPTAC or NLST with compatible labels and features. The
paper remains valid as a benchmark audit if this limitation is explicit.

## Novelty collision and revised positioning

Recent PathoROB and related 2026 work already probes medical-center information
in pathology foundation models, constructs controlled correlations and studies
robustification. Therefore, site decodability is supporting evidence, not the
novel contribution. The defensible center of this paper is the estimand-aware
empirical-support certificate for real subtype registries with nested
site--label support, plus the demonstration that commonly reported internal
metrics cannot estimate the desired site-standardized quantity.

WISP remains exploratory. Its current paired patient-bootstrap confidence
interval overlaps zero and it must not be advertised as an effective method.
