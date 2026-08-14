# Future Method Protocol Template

> [!NOTE]
> This template MUST be fully specified and locked BEFORE executing any new routing method on the canonical outer test set.

---

## 1. Method Specification
- **Model Name**: `[TO_BE_FILLED]`
- **Selector Input**: `[TO_BE_FILLED]` (e.g. patch embeddings, group representations $H$, spatial features)
- **Teacher Target**: `[TO_BE_FILLED]` (e.g. LOO margin contribution $d_{\text{margin}}$, Shapley values, zero-shot probes)
- **Teacher Generation Protocol**: `[TO_BE_FILLED]`
- **Cross-Fitting Protocol**: `[TO_BE_FILLED]` (e.g. $K$-fold cross-fitting on training split to prevent teacher leak)

---

## 2. Selection & Optimization Rules
- **$k$ Selection Rule**: `[TO_BE_FILLED]` (e.g. validation-tuned $k$, fixed fraction of $G$, adaptive dynamic threshold)
- **Loss Function**: `[TO_BE_FILLED]`
- **Optimizer & Hyperparameters**: `[TO_BE_FILLED]` (LR, weight decay, batch size, scheduler)
- **Validation Stopping Criterion**: `[TO_BE_FILLED]`
- **Primary Endpoint**: `[TO_BE_FILLED]` (Patient-level AUROC)
- **Secondary Endpoints**: `[TO_BE_FILLED]` (Patient-level AUPRC, ACC, Brier)

---

## 3. Decision & Evaluation Boundaries
- **Go/No-Go Decision Thresholds**: `[TO_BE_FILLED]` (e.g. $\Delta \text{AUROC} \ge +0.015$ over baseline on validation splits)
- **Allowed Ablations**: `[TO_BE_FILLED]`
- **Test Set Execution Target Date**: `[TO_BE_FILLED]`
