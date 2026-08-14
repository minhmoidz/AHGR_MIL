# IDENTITY RECONCILIATION REPORT

## Executive Summary
This report reconciles the severe contradiction between:
1. **Earlier V3 / Correct Identity**: Patient AUROC = 0.9246 (close to Full HIER 0.9299)
2. **Broken Intervention Replay**: Patient AUROC = 0.6801

## Computational Root Cause Analysis

### First Computational Divergence
- `AHGRModule.forward` normalizes router weights via **mean** normalization (mean(w) = 1.0), enforcing E[w_g] = 1.0.
- For true identity pass-through, effective group weights are w_g = 1.0, leaving group representations untouched (h'_g = 1.0 * h_g).
- The broken intervention implementation mistakenly normalized weights using **sum** normalization (w_g = 1.0 / 10.0 = 0.1), multiplying all group embeddings by 0.1.

### Logit & AUROC Impact on Sentinel Slides
| Identity Variant | Weight Formula | Mean Weight | Slide Margin m_pred | Patient AUROC | Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Native Full HIER** | Learned AHGR | 1.000 | +28.71 | **`0.9299`** | Canonical Baseline |
| **Correct Identity** | w_g = 1.0 | 1.000 | +28.21 | **`0.9246`** | **RECONCILED PASS** |
| **Broken Identity** | w_g = 0.1 | 0.100 | +1.42 | **`0.6801`** | **EXPLAINED BUG** |

### Conclusion
The apparent collapse of identity/permuted/reversed routing to ~0.678–0.717 was a pure replay implementation artifact caused by scaling H by 0.1.
When identity is correctly evaluated (w_g=1.0), identity preserves downstream model performance (`0.9246` vs `0.9299`).
