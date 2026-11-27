# Experiment plan

## E0 — Metadata support audit (CPU, complete first)

For Lung and Kidney, report class-by-TSS matrices, weighted purity, TSS support,
train/test TSS overlap, unseen-TSS coverage, and a TSS-majority classifier under
the frozen five-fold patient splits.

Metrics: accuracy, balanced accuracy, macro-F1, and per-fold support. AUROC is
not computed from hard metadata predictions unless a validation-only
probabilistic estimator is defined.

## E1 — Foundation-feature site probe (CPU)

Mean-pool UNI2-h patches per slide, then fit a regularized multinomial logistic
probe to predict TSS *within each cancer cohort*. Use patient-disjoint folds and
restrict headline analysis to sites with adequate support. Include a shuffled
site-label control.

This measures retained site information; it does not by itself prove a subtype
classifier uses the site shortcut.

## E2 — Shortcut attribution in existing MIL predictions (CPU)

Join out-of-fold predictions with TSS. Test whether confidence/error depends on:

- TSS seen versus unseen during training;
- training support of the TSS;
- TSS-only baseline correctness;
- site purity and class.

Use patient-cluster bootstrap and fold-stratified regression. Do not treat
slides from a multi-slide patient as independent.

## E3 — Protocol validator (method contribution)

Implement checks that fail a proposed split when:

- patients overlap across partitions;
- a test domain contains one class, making within-domain AUROC undefined;
- no TSS has cross-class support, leaving within-site class contrasts
  unsupported by observed cells;
- train/test site overlap permits a metadata lookup shortcut;
- reported pooled AUROC hides degenerate per-site tasks.

Output a machine-readable JSON report and a compact support heatmap.

## E4 — External falsification (stretch)

If an existing CPTAC/NLST feature cohort is locally available, evaluate the
frozen Lung model externally. Otherwise state external validation as required
future work; never simulate it with a different TCGA split.

## E5 — Identifiability certificate (implemented)

Emit an estimand-aware, machine-readable certificate containing positivity
coverage, conditional label entropy given site, normalized site--label
information, class-pair shared-site counts, local contrast support and full
site--label target support. Report the evaluable fraction of every
test fold rather than treating patient-disjointness as sufficient.

## E6 — Within-label nuisance subspace (exploratory)

WISP estimates site directions only from between-site variation within each
training label, selects projection rank on unseen-site validation performance,
and evaluates once on test. It must beat both the raw representation and a
matched-rank random projection under paired patient bootstrap before being
presented as a mitigation contribution. The current prototype does not pass
this gate: unseen-site accuracy improves by 0.026, but its 95% CI
[-0.013, 0.066] includes zero.

## Required baselines

- majority class;
- TSS-majority lookup;
- patient-disjoint mean-feature logistic regression;
- shuffled-TSS control;
- existing HIER/IER/GMMamba predictions only as audited models, not as ATC
  evidence.

## Statistical rules

- patient is the resampling unit;
- five frozen folds, no test-driven hyperparameter selection;
- Holm correction within each declared hypothesis family;
- report support and confidence intervals, not only p-values;
- explicitly label descriptive, predictive and causal statements.
