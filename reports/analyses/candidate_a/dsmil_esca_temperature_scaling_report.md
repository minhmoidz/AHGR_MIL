# DSMIL Direct ESCA Validation-Only Temperature Scaling

Status: exploratory Candidate A calibration run

This report uses replay-verified DSMIL validation exports for Direct TCGA-ESCA folds 0-4 and applies a scalar temperature fitted on each fold's validation predictions to the matching historical test predictions.

- Fold table: `/home/minhtt/Gmmamba_ours/reports/analyses/candidate_a/dsmil_esca_temperature_scaling_fold.tsv`
- Aggregate table: `/home/minhtt/Gmmamba_ours/reports/analyses/candidate_a/dsmil_esca_temperature_scaling_aggregate.tsv`

## Aggregate means

- Temperature mean: 0.726675
- Test ECE10 mean before: 0.104343
- Test ECE10 mean after: 0.087298
- Test Brier mean before: 0.085701
- Test Brier mean after: 0.081046
- Test NLL mean before: 0.297836
- Test NLL mean after: 0.313397

AUROC/AUPRC and hard predictions are asserted invariant by construction and verified for every fold.
