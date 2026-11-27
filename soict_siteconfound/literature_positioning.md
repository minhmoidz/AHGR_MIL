# Literature positioning (checked 2026-09-02)

## What is no longer novel enough

- Predicting acquisition site from pathology foundation-model embeddings.
- Showing that site signatures hurt unseen-center performance.
- Constructing synthetic training sets with increasing site--label correlation.
- Generic feature robustification or domain adversarial training without a new
  estimand or external validation.

PathoROB (Kömen et al., Nat Commun 17:5218, 2026) already evaluates many foundation models, controlled correlations,
downstream MIL failure and multiple robustification families:
https://www.nature.com/articles/s41467-026-73923-2

FLEX (Huang et al., Nat Commun 16:11485, 2025, DOI 10.1038/s41467-025-66300-y)
adapts pathology foundation features with a task-specific information
bottleneck, validated across three cohorts totalling >9,900 slides, to improve
cross-domain generalisation and demographic fairness:
https://www.nature.com/articles/s41467-025-66300-y
(The earlier description here — "site-preserved validation … external
CPTAC/in-house evaluation" — was not supported by the verified abstract.
Corrected 2026-09-04.)

Kömen et al. (arXiv:2411.05489, 2024) show that pathology foundation-model
embeddings retain distinct hospital signatures that stain normalisation does not
remove: https://arxiv.org/abs/2411.05489
(The OpenReview id `Ty0ZlJOZQ0` previously cited here could not be verified;
see `manuscript/citation_audit.md`.)

## Defensible gap for this repository

The current work should focus on whether a *requested evaluation estimand has
empirical positivity under the observed site--label support*. Existing robustness benchmarks
often curate balanced class-by-center subsets precisely to make comparisons
possible. Real subtype registries can have structural zeros everywhere; in that
case no split repair, adversarial loss or pooled AUROC can recover the missing
counterfactual support.

The proposed contribution is therefore CABV: an estimand-aware certificate that
separates patient leakage, train/test site familiarity, local within-site
contrast support and full site--label target support. Feature probes and
MIL errors are case-study evidence rather than the primary novelty.

## Evidence still needed for a strong paper

1. Apply CABV to substantially more published benchmark registries, not only
   the two tasks available locally.
2. Validate certificate decisions on synthetic support patterns with known
   ground truth and on at least one balanced multi-center dataset.
3. Compare CABV findings with conclusions produced by patient-random,
   site-held-out and site-preserved protocols.
4. Obtain external CPTAC/NLST data if making any clinical-generalization claim.
5. Treat WISP as exploratory unless a preregistered repeat or external cohort
   yields a paired confidence interval excluding zero.
