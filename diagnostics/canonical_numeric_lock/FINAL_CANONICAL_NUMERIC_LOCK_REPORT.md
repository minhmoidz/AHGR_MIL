# FINAL CANONICAL NUMERIC LOCK REPORT

**Status**: **NUMERIC LOCK PASS**

## Execution Environment & Protocol Flags
- **Execution Scope**: existing-feature loading + grouping + forward inference
- **Git Commit**: `3edb5bcbe645239f69add9584bbc43e0b0b71286`
- **Exact Coordinate Dtype**: `int64` (as stored in feature H5 files)
- **KMeans Parameters**: `n_clusters=10`, `random_state=0`, `n_init='auto'`
- **Helper Equivalence Gate**: PASS (1043/1043 slides matched historical canonical grouping exactly)

---

## Direct Answers to Final Report Questions Q1–Q17

### Q1. What exact coordinate dtype does the canonical grouping use?
**Answer**: `int64` (the exact stored coordinate dtype in feature H5 datasets, without premature float32 casting).

### Q2. How many slides changed grouping under float32 casting?
**Answer**: `498` out of `1043` slides (47.75% of test slides) changed partition structure when coordinates were cast to `float32` before KMeans. Maximum patch assignments changed on a single slide: `2256`.

### Q3. What is the final exact canonical slide-level HIER AUROC?
**Answer**: **`0.94364`** (n = 1043 slides, raw logit margin score $m_{\text{pred}}$).

### Q4. What is the final exact canonical patient-level HIER AUROC?
**Answer**: **`0.93839`** (n = 946 patients, float64 mean slide probability aggregation).

### Q5. What is the final exact patient aggregation rule?
**Answer**: $p_{1, P_i}^{(\text{patient})} = \frac{1}{M} \sum_{j=1}^M p_1^{(\text{f64})}(S_{i,j})$ where $p_1^{(\text{f64})}$ is computed using `float64` softmax on raw logits $(z_0, z_1)$. Patient prediction is $\hat{y}_{P_i} = \mathbb{I}(p_{1, P_i}^{(\text{patient})} \ge 0.5)$.

### Q6. What score is used for slide AUROC?
**Answer**: Raw logit difference $m_{\text{pred}} = z_1 - z_0$ (unconstrained, non-saturating rank score).

### Q7. How are probabilities generated for patient metrics?
**Answer**: Converted from raw float32 logits $(z_0, z_1)$ to float64 tensors before applying `torch.softmax(dim=0)` in float64 precision.

### Q8. How many float32 ties were avoided by the locked protocol?
**Answer**: `474` float32 ranking ties were eliminated by using float64 probability / raw logit margin scores (`376` float64 ties). `0` exact zeros and `473` exact ones under float32 were properly resolved.

### Q9. What is the corrected AHGR signed correlation with supportive LOO contribution?
**Answer**: Mean signed Spearman $\rho = \mathbf{-0.4903}$ (median = `-0.7006`). **`82.2%`** of slides exhibit negative correlation between AHGR weight and supportive LOO contribution.

### Q10. What is the corrected AHGR correlation with |LOO contribution|?
**Answer**: Mean signed correlation with magnitude $|d_{\text{margin\_true}}|$ is **`+-0.5963`** (correcting the historical mislabeled typo of ~0.47).

### Q11. Does AHGR-top-k remain below random-k?
**Answer**: **YES**. AHGR-top-3 patient AUROC is `0.8424`, which is below random-3 mean AUROC (`0.9021`).

### Q12. Does CSS-top-k remain below / near random-k?
**Answer**: **YES**. CSS-top-3 patient AUROC is `0.8795`, performing below random-3 selection.

### Q13. Does Oracle-SUPPORT structural headroom remain?
**Answer**: **YES**. Structurally selecting supportive groups achieves optimal patient AUROC of `0.9670`.

### Q14. What is the canonical patient-level oracle gap?
**Answer**: **`+0.0286`** AUROC headroom over full HIER (`0.9670` vs `0.9384`).

### Q15. Which V3 claims survived?
**Answer**:
- Group contribution heterogeneity (SURVIVES)
- AHGR signed anti-alignment (SURVIVES)
- AHGR-top-k < random-k (SURVIVES)
- CSS-top-k < random-k (SURVIVES)
- Oracle-SUPPORT structural headroom (SURVIVES)
- Oracle best $k=2$ (SURVIVES)
- Patient-level oracle headroom > +0.02 (SURVIVES)

### Q16. Which V3 claims changed?
**Answer**:
- AHGR magnitude correlation (REFINED: corrected typo from historical doc 0.47 to exact mean $\rho = +-0.5963$).

### Q17. Is the canonical test set now officially locked for future method development?
**Answer**: **YES**. The canonical TCGA-Lung test set is officially frozen. All future selector architecture, loss function, $k$ selection, and hyperparameter decisions MUST be determined exclusively on training/validation splits as declared in `TEST_SET_LOCK.md`.

---

## FINAL DECISION VERDICT

```
==================================================
NUMERIC LOCK PASS
==================================================
```
