# TransMIL Direct ESCA Validation-Only Temperature Scaling

Status: exploratory Candidate A calibration run

This report uses replay-verified TransMIL validation exports for Direct TCGA-ESCA folds 0-4 and applies a scalar temperature fitted on each fold's validation predictions to the matching historical test predictions.

- Fold table: `/home/minhtt/Gmmamba_ours/reports/analyses/candidate_a/transmil_esca_temperature_scaling_fold.tsv`
- Aggregate table: `/home/minhtt/Gmmamba_ours/reports/analyses/candidate_a/transmil_esca_temperature_scaling_aggregate.tsv`

## Aggregate means

- Temperature mean: 2.124517
- Test ECE10 mean before: 0.070882
- Test ECE10 mean after: 0.071544
- Test Brier mean before: 0.068600
- Test Brier mean after: 0.064601
- Test NLL mean before: 0.398678
- Test NLL mean after: 0.261412

AUROC/AUPRC and hard predictions are asserted invariant by construction and verified for every fold.
