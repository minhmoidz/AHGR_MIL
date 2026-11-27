# prior_art_competition_table.md — CGGR (SOICT 2026)

> Stage 6 artifact. Threat levels: LOW (easily differentiated), MEDIUM (needs
> delta), HIGH (subsumes part of the contribution), CRITICAL (same mechanism).

| # | Paper | Mechanism | Relevance to CGGR | Threat | Differentiation |
|---|-------|-----------|-------------------|--------|-----------------|
| 1 | MoEMambaMIL (arxiv:2603.06378, 2026) | Learned MoE routing in Mamba MIL with utilization-balancing loss | Learned router in Mamba WSI; shows routing collapse; uses content-based routing (not entropy) | MEDIUM | CGGR uses LOO-marginal labels (supervised, decision-grounded) vs load-balancing (unsupervised, nongrounded); LOO is a causal label, not a heuristic |
| 2 | AEM: Attention Entropy Maximization (MICCAI 2025) | Increase attention entropy to prevent overconcentration; assumes entropy↔accuracy correlation | Direct prior: entropy-based selection in MIL; the assumption CGGR falsifies | MEDIUM | CGGR empirically shows (via audit v3) that entropy is anti-aligned (−0.255); AEM never tested this assumption |
| 3 | Cluster-Level Sparse MIL (arxiv:2509.11034, 2025) | Group-lasso cluster selection at fixed K | Group-level selection (same structural level as CGGR); sparsity-driven | MEDIUM | CGGR replaces sparsity heuristic with contribution-grounded MLP; adaptive k-sweep, not fixed K |
| 4 | Boundary-Aligned Contribution Routing (collision hit, 2026) | Learned contribution router validated via Spearman correlation in object detection | Same mechanism family (learned contribution router, alignment validation); closest threat | HIGH | CGGR operates in WSI-MIL (bag-level, group-select, top-k hard selection, Mamba scan); causal-separation constraint (input z_g excludes all uncertainty stats); LOO marginal labels are bag-level, not modality-level |
| 5 | BagShift (arxiv:2608.15970v1, 2026) | Measures patch-selection effect on bag decisions in WSI | Provides the measurement primitive CGGR's router is trained on | LOW | BagShift measures; CGGR selects using the measurement. Complementary, not competing |
| 6 | Learnable Token Sparsification (arxiv:2606.08641, 2026) | Learned scorer for token importance; top-k selection in WSI-VL | Hard top-k selection errors; learned scorer may drop critical tiles | MEDIUM | CGGR uses LOO supervision (not prediction-head attention) as the target; k-sweep + oracle ceiling bound the selection risk |
| 7 | ADMIL (arxiv:2608.22066, 2025) | PriorNet predicts teacher attention for selective inference | Learned attention selector fidelity gap vs oracle | MEDIUM | CGGR targets LOO marginal, not attention distillation — the oracle is the bag decision itself, not a teacher |
| 8 | Rényi Attention Entropy for Patch Pruning (2026) | Uses entropy as patch-level importance proxy for pruning | Establishes entropy as a fragile proxy; precedent for CGGR's diagnosis | LOW | CGGR's LOO target is a stricter, label-grounded replacement |
| 9 | DTFD-MIL (CVPR 2022) | Pseudo-bag distillation for hierarchical MIL | Hierarchical group-level MIL foundation | LOW | CGGR's groups are coordinate KMeans, not random pseudo-bags; selection is learned, not random |
| 10 | GMMamba (original, 2024) | Group-based Mamba MIL with KMeans spatial grouping | The backbone CGGR builds on | LOW | CGGR adds a contribution-grounded router; the backbone is unchanged |

**Overall threat assessment:** MEDIUM (manageable via WSI-MIL-specific framing + causal-separation control).