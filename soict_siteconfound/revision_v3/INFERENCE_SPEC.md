# INFERENCE_SPEC (W4, post-review) — one estimand, domain-cluster resampling

Implementation: `soict_siteconfound/inference_engine.py`, tested in
`soict_siteconfound/test_inference_engine.py`. Recompute script:
`revision_v3/w4_inference_recompute.py` -> `results/revision_v3/inference_gap_recompute.csv`.

## The R06 defect this fixes

The pre-revision Table 4 reported, for the accuracy row, a point estimate + CI computed with one
weighting (a fold x label standardized average, patient-weighted within each stratum) and a
p-value computed with a DIFFERENT weighting (a site-level permutation statistic, `site_permutation.
estimate` in `results/oof_clustered_inference.json`, itself a different number from the reported
gap). Concretely, for MIL-A: reported gap `0.133` (matches `fold_label_standardized_gap` computed
here almost exactly: `0.132508`) but reported p-value came from a statistic whose own point
estimate is `0.110`, a different number entirely -- the estimate and the p-value were never
testing the same quantity.

## The fix

1. **One estimand, chosen once and used everywhere it is reported:** `fold_label_standardized_gap`
   -- mean over (fold,label) strata of the within-stratum (seen minus unseen) outcome mean, each
   stratum weighted equally, patients weighted equally within a stratum. Strata missing either
   group are dropped (not treated as a zero gap) and the drop count is reported (`n_missing_
   strata` diagnostics in the engine, exercised by test_inference_engine.py).
2. **One resampling procedure for both the CI and the p-value:** `domain_cluster_bootstrap`
   resamples whole TSS domains with replacement -- every record of a resampled domain, across
   every fold and label it appears in, moves together (R07: 57/68 lung TSS codes repeat across
   folds; an independent per-patient or per-fold-unit resample would break that dependence). The
   reported CI and the two-sided p-value (a simple pivotal bootstrap test: `2 * min(P(gap<=0),
   P(gap>=0))` under the bootstrap distribution) both come from the SAME set of bootstrap
   replicates of the SAME statistic.
3. **Same evaluator across models:** `build_evaluator_frame` + `domain_cluster_bootstrap` are
   applied identically to MIL-A, MIL-B and the mean-logistic baseline in
   `w4_inference_recompute.py` -- no per-model special-casing.

## What this does NOT cover yet (honest gaps)

- Only the **accuracy** outcome is recomputed this way. Brier, NLL and Confidence (the secondary
  family in the pre-revision Table 4) still use the old pipeline and still carry the R06 estimand/
  weighting mismatch, and R17's open NLL/clipping question. Not fixed this pass.
- The bootstrap p-value is a simple percentile-pivotal test, not a separately validated
  permutation null with checked Type-I error under a null simulation (plan Sect 6.5 / W4.7). It is
  reported as what it is -- a bootstrap-derived p-value sharing the CI's resampling scheme -- not
  as an exact test with proven size.
- Site-size / small-cluster sensitivity (plan W4.10) is not separately re-examined here.

## Verification

```
python3 -m pytest soict_siteconfound/test_inference_engine.py -q   # 7 passed
python3 soict_siteconfound/revision_v3/w4_inference_recompute.py   # ~5 min (10,000-rep bootstrap x 3 models)
```

Real numbers from this pass (`results/revision_v3/inference_gap_recompute.csv`):

| Model | Standardized gap | Pooled gap (non-standardized) | Domain-cluster 95% CI |
|---|---:|---:|---:|
| MIL-A (HIER) | 0.1325 | 0.1257 | [0.0175, 0.2721] |
| MIL-B (IER) | 0.1336 | 0.1316 | [0.0179, 0.2545] |
| mean-logistic | 0.1584 | 0.1490 | [0.0096, 0.2626] |

All three domain-cluster 95% CIs exclude 0, i.e. the seen/unseen gap remains distinguishable from
0 even under the more conservative (dependence-preserving) resampling -- but the CIs are wide and
overlap substantially across all three predictors, so this does not support ranking the three
predictors' gaps against each other.
