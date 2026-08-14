# CANONICAL TCGA-LUNG RESULT REFERENCE

**Dataset**: TCGA-Lung (1,043 test slides / 946 test patients across 5 5-fold CV splits)  
**Status**: **NUMERIC LOCK PASS — CANONICAL REFERENCE FROZEN**

---

## 1. Primary Benchmark Performance Metrics

| Metric Level | Evaluation Unit | Primary Score Vector | Canonical Value | Precision / Protocol |
| :--- | :--- | :--- | :---: | :--- |
| **Slide-level AUROC** | $n = 1,043$ slides | Raw logit difference $m_{\text{pred}} = z_1 - z_0$ | **`0.94364`** | Float64 logit subtraction, non-saturating |
| **Patient-level AUROC** | $n = 946$ patients | Mean slide probability $\frac{1}{M} \sum p_1^{(\text{f64})}$ | **`0.93839`** | Float64 softmax applied before slide mean |
| **Oracle-SUPPORT AUROC** | $n = 946$ patients | Best subset size $k = 2$ supportive groups | **`0.9670`** | Structural upper bound ($+0.0286$ headroom) |
| **AHGR-top-3 AUROC** | $n = 946$ patients | Learned top-3 selection | **`0.8424`** | Anti-aligned selection ($<$ random-3 mean `0.9021`) |

---

## 2. Mandatory Canonical Execution Contract

1. **Coordinate Dtype**: Must use stored **`int64`** coordinates directly from H5 files (`coords_raw.dtype == np.int64`). `498/1043` slides change grouping under `float32` cast.
2. **KMeans Algorithm**: `n_clusters=10`, `random_state=0`, `n_init='auto'`.
3. **Slide Scoring**: Raw logit difference $m_{\text{pred}} = z_1 - z_0$ (eliminates 351 float64 / 474 float32 probability saturation ties at `1.0`).
4. **Patient Aggregation**: Convert float32 logits to float64 tensors $\to$ `torch.softmax(dim=0)` in float64 $\to$ arithmetic mean per patient.

---

## 3. Reference Artifact Registry

- **Full Master Report**: [FINAL_CANONICAL_NUMERIC_LOCK_REPORT.md](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/FINAL_CANONICAL_NUMERIC_LOCK_REPORT.md)
- **V3 Oracle Audit Summary**: [ROUTING_ORACLE_AUDIT_V3_CANONICAL.md](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/ROUTING_ORACLE_AUDIT_V3_CANONICAL.md)
- **V3 Claim Survival Table**: [claim_survival_table.csv](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/claim_survival_table.csv)
- **Master Summary Data**: [canonical_summary.json](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/canonical_summary.json)
- **Forward Execution Spec**: [CANONICAL_FORWARD_SPEC.md](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/CANONICAL_FORWARD_SPEC.md)
- **Evaluation Protocol**: [CANONICAL_EVALUATION_PROTOCOL.md](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/CANONICAL_EVALUATION_PROTOCOL.md)
- **Outer Test Set Lock**: [TEST_SET_LOCK.md](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/TEST_SET_LOCK.md)
- **Execution Environment**: [EXECUTION_ENVIRONMENT.md](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/EXECUTION_ENVIRONMENT.md) & [EXECUTION_ENVIRONMENT.json](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/EXECUTION_ENVIRONMENT.json)
- **Full Test Predictions (1,043 slides)**: [canonical_full_hier_predictions.csv](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/canonical_full_hier_predictions.csv)
- **Grouping Hashes & Fingerprints**: [canonical_grouping_fingerprints.csv](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/canonical_grouping_fingerprints.csv)
- **Coordinate Reconciliation Audit**: [grouping_dtype_reconciliation.csv](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/grouping_dtype_reconciliation.csv)
- **Score Precision Tie Audit**: [score_precision_audit.csv](file:///home/minhtt/Gmmamba_ours/diagnostics/canonical_numeric_lock/score_precision_audit.csv)
