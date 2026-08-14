# Ours-GMMamba TCGA-Lung Temperature Scaling Report

- Protocol: `direct-root-lung647`
- Dataset: `TCGA-Lung`
- Folds evaluated: 5
- Mean fitted temperature: 3.8051 (range: [2.0732, 7.4844])

## Pooled Test Set Calibration Impact

- **NLL**: 0.2645 -> **0.3726**
- **ECE10**: 0.0446 -> **0.1679**
- **Brier**: 0.0691 -> **0.1052**
- **AUROC**: 0.9399 (invariant)
- **AUPRC**: 0.9616 (invariant)

