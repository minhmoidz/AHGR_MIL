# ACMIL Direct ESCA Validation-Only Temperature Scaling

Status: exploratory Candidate A calibration run

This report uses replay-verified ACMIL validation exports for Direct TCGA-ESCA folds 0-4 and applies a scalar temperature fitted on each fold's validation predictions to the matching historical test predictions.

- Fold table: `/home/minhtt/Gmmamba_ours/reports/analyses/candidate_a/acmil_esca_temperature_scaling_fold.tsv`
- Aggregate table: `/home/minhtt/Gmmamba_ours/reports/analyses/candidate_a/acmil_esca_temperature_scaling_aggregate.tsv`

## Aggregate means

- Temperature mean: 1.095956
- Test ECE10 mean before: 0.086327
- Test ECE10 mean after: 0.097152
- Test Brier mean before: 0.083064
- Test Brier mean after: 0.080602
- Test NLL mean before: 0.277598
- Test NLL mean after: 0.296725

AUROC/AUPRC and hard predictions are asserted invariant by construction and verified for every fold.
