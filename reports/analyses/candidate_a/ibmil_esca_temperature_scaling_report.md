# IBMIL Direct ESCA Validation-Only Temperature Scaling

Status: exploratory Candidate A calibration run

This report uses replay-verified IBMIL validation exports for Direct TCGA-ESCA folds 0-4 and applies a scalar temperature fitted on each fold's validation predictions to the matching historical test predictions.

- Fold table: `/home/minhtt/Gmmamba_ours/reports/analyses/candidate_a/ibmil_esca_temperature_scaling_fold.tsv`
- Aggregate table: `/home/minhtt/Gmmamba_ours/reports/analyses/candidate_a/ibmil_esca_temperature_scaling_aggregate.tsv`

## Aggregate means

- Temperature mean: 0.594305
- Test ECE10 mean before: 0.189056
- Test ECE10 mean after: 0.097407
- Test Brier mean before: 0.145111
- Test Brier mean after: 0.106213
- Test NLL mean before: 0.481258
- Test NLL mean after: 0.366199

AUROC/AUPRC and hard predictions are asserted invariant by construction and verified for every fold.
