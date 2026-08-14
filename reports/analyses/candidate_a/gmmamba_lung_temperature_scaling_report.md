# GMMamba TCGA-Lung Temperature Scaling Report

- Protocol: `direct-root-lung647`
- Dataset: `TCGA-Lung`
- Folds evaluated: 5
- Mean fitted temperature: 3.8051 (range: [2.0732, 7.4844])

## Pooled Test Set Calibration Impact

- **NLL**: 0.5927 -> **0.2382**
- **ECE10**: 0.0611 -> **0.0208**
- **Brier**: 0.0678 -> **0.0585**
- **AUROC**: 0.9659 (invariant)
- **AUPRC**: 0.9749 (invariant)

