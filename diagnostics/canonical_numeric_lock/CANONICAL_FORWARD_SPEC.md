# Canonical HIER Forward Specification

This document provides the authoritative, exact specification of the forward execution path used for HIER-MIL evaluation.

---

## 1. Pipeline Component Trace

| Component | Canonical Source Location | Exact Function / Layer | Protocol Rule |
|---|---|---|---|
| Feature Loading | `data/TCGA-Lung/all_features/*.h5` | Dataset key `features` | Loaded as `float32`, shape `(1, N, 1536)` |
| Coordinate Loading | `data/TCGA-Lung/all_features/*.h5` | Dataset key `coords` | Loaded as stored `int64` (NO premature `float32` cast before KMeans) |
| Grouping Utility | `Meta_Ours/utils/canonical_grouping.py` | `CanonicalGrouping.group_wsi` | `sklearn.cluster.KMeans(n_clusters=10, random_state=0, n_init='auto')` on stored NumPy array |
| Group Ordering | `Meta_Ours/utils/canonical_grouping.py` | `indicer` | Group index $0 \dots 9$ in cluster label order |
| IER Patch Embedding | `Meta_Ours/models/IER_patch.py` | `IERPatch.forward(fg, return_aux=False)` | Input $(1, N_k, 1536) \to (1, N_k, 512)$ |
| IMM Group Pooling | `Meta_Ours/utils/createmode.py` | `basedmodel.forward(fg, first=True)` | Group-level sequence aggregation $\to (1, 1, 512)$ |
| Group Concatenation | `diagnostics/scripts/dump_logits.py` | `torch.cat(group_embeddings, dim=1)` | Concatenate 10 group embeddings $\to H \in \mathbb{R}^{1 \times 10 \times 512}$ |
| AHGR Weighting | `Meta_Ours/models/AHGR_module.py` | `AHGRModule.forward(H, return_logits=False)` | Group self-attention weighting with temperature $\tau=1.0$ |
| CSS Memory State | `Meta_Ours/models/CSS_memory.py` | `memory.msg_states` | Sequential append of group state vectors $\to (1, 10, 1, 512)$ |
| Classifier | `Meta_Ours/models/createmode.py` | `super_token_model` + `classifymodel` | Token aggregation and linear classification to raw logits $(z_0, z_1)$ |
| Checkpoint Path | `results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth` | `torch.load` | Exact saved model weights per fold ($f \in \{0,1,2,3,4\}$) |
| Model Mode | All PyTorch modules | `.eval()` | Evaluation mode (`torch.no_grad()`) |
| Execution Device | PyTorch CUDA / CPU | `cuda` | Deterministic GPU inference |

---

## 2. Model Evaluation Execution Flow

```python
# Canonical Forward Loop (PyTorch Pseudocode)
with torch.no_grad():
    features, coords = load_h5("TCGA-Lung/all_features/slide.h5")
    # 1. Grouping on stored dtype (int64)
    feat_groups = canonical_group_wsi(features, coords, groups_num=10, random_state=0)
    
    # 2. Extract group embeddings H
    group_embeddings = []
    for fg in feat_groups:
        fg = ier_module(fg)
        h = basedmodel(fg, first=True)
        group_embeddings.append(h)
    H = torch.cat(group_embeddings, dim=1) # (1, 10, 512)
    
    # 3. AHGR Group Weighting
    H_weighted = ahgr_module(H)
    
    # 4. CSS Memory & Classifier
    memory.clear_memory()
    for i in range(10):
        memory.msg_states.append(H_weighted[:, i:i+1, :])
    x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
    sf = super_token_model.stoken_forward(x)
    logits = classifymodel(sf)["logits"].flatten() # (z0, z1)
```

---

## 3. Mandatory Guardrails

1. **No Coordinate Dtype Modification**: Do NOT call `coords.float()` or cast coordinates before passing to KMeans.
2. **Deterministic Clustering Seed**: `random_state=0` is required for all grouping operations.
3. **No Saturated Probability Intermediate**: Logits $(z_0, z_1)$ must be extracted directly before any probability transformation.
