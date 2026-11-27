# SOICT idea survey — 2026-09-02

## Decision

The strongest submission is a **faithfulness/mechanism paper**, not another
unqualified router-superiority paper.

Working title:

> When Uncertainty Misroutes: A Counterfactual Faithfulness Audit of Group
> Routing in Mamba-Based WSI Multiple-Instance Learning

Primary question: does the score used to route a group faithfully measure that
group's signed contribution to the slide decision?

The repository already contains the central observation: entropy routing is
anti-aligned with leave-one-group-out contribution on fold 0, while oracle
selection exposes headroom. The immediate research task is to establish whether
that observation is stable across folds, patients, classes, sites and seeds.

## Why this direction

1. The current learned per-group surrogate does not beat random selection at
   the default operating point and integrated training degrades validation AUC.
   A method-superiority claim is therefore unsupported.
2. Per-group content statistics omit bag context, although group contribution
   is interaction-dependent. This is consistent with xMIL's argument that
   histopathology explanations must account for context and instance
   interactions.
3. Dynamic RL selection, counterfactual sub-bag assessment and general MIL
   explanation are already occupied by strong prior art. Merely adding top-k,
   leave-one-out labels or a policy network is not a safe novelty claim.
4. A reproducible falsification of entropy-as-importance specifically in
   hierarchical Mamba routing, with patient-level statistics and deployment
   consequences, remains a focused and defensible SOICT contribution.

## Closest prior work and boundary

- GMMamba (ICCV 2025) introduces group masking for WSI classification. Our
  question is downstream: whether group-routing scores in this hierarchy are
  faithful to the final decision.
  https://openaccess.thecvf.com/content/ICCV2025/html/Zheng_GMMamba_Group_Masking_Mamba_for_Whole_Slide_Image_Classification_ICCV_2025_paper.html
- Dynamic Policy-Driven Adaptive MIL (CVPR 2024) jointly learns instance
  sampling with reinforcement learning. Therefore “learned selection” alone is
  not novel.
  https://openaccess.thecvf.com/content/CVPR2024/html/Zheng_Dynamic_Policy-Driven_Adaptive_Multi-Instance_Learning_for_Whole_Slide_Image_Classification_CVPR_2024_paper.html
- CIMIL (AAAI 2024) uses counterfactual sub-bag assessment and hierarchical
  instance search. Therefore “counterfactual selection” alone is not novel.
  https://ojs.aaai.org/index.php/AAAI/article/view/28135
- xMIL studies faithful, interaction-aware explanations and shows that
  attention is not automatically an explanation. Our boundary is a targeted
  audit of an entropy-based *routing mechanism*, its effect on prediction, and
  patient-level failure modes rather than a general XAI framework.
  https://arxiv.org/abs/2406.04280
- Contrastive Integrated Gradients (WACV 2026) introduces attribution and
  faithfulness metrics for WSI MIL. It should be cited and used as a benchmark,
  not claimed as our invention.
  https://openaccess.thecvf.com/content/WACV2026/html/Vu_Contrastive_Integrated_Gradients_A_Feature_Attribution-Based_Method_for_Explaining_Whole_Slide_Image_Classification_WACV_2026_paper.html
- PSA-MIL (WACV 2026) uses probabilistic spatial priors and diversity loss. It
  makes a generic spatial-attention novelty claim risky, but motivates a
  spatial stratification of routing failures.
  https://openaccess.thecvf.com/content/WACV2026/html/Peled_PSA-MIL_A_Probabilistic_Spatial_Attention-Based_Multiple_Instance_Learning_for_Whole_WACV_2026_paper.html

## Locked contribution claims

Claims allowed before new experiments:

1. A protocol and metric suite for comparing routing score with signed
   counterfactual group contribution.
2. Fold-0 evidence that entropy is anti-aligned and entropy top-k underperforms
   random top-k.
3. Negative evidence that a context-free content-statistics surrogate does not
   reliably recover oracle ranking.

Claims requiring new evidence:

1. Anti-alignment generalizes across all five folds.
2. It is stable at patient level and under seed/bootstrap uncertainty.
3. It differs by class, tissue site, patch count or spatial group geometry.
4. Any proposed correction improves held-out patient AUROC over identity,
   entropy and random controls.

Forbidden claims without substantially more evidence:

- state of the art;
- first counterfactual MIL method;
- first learned selector;
- clinical validity;
- router improvement based only on fold 0 or a test-selected operating point.

## Minimal experiment program

### E1 — Five-fold frozen-checkpoint audit (completed; corrected rerun pending GPU)

Use existing canonical checkpoints; no retraining. For every held-out slide and
group, export entropy score, applied weight, signed LOO logit contribution,
absolute contribution, class, patient, patch count and spatial group summary.

Report:

- pooled and per-slide Spearman correlation with patient-cluster bootstrap CI;
- entropy/identity/random/oracle top-k curves for k=1..10;
- deletion and insertion AUC curves;
- patient-level AUROC, Brier and NLL;
- fold-wise forest plot, never pooled-slide-only inference.

Status 2026-09-02: existing V3 artifacts already cover all 1,043 OOF slides and
946 patients. Patient-cluster CIs and stratified analysis have been added under
`diagnostics/routing_oracle_audit_v3/paper_analysis/`. A native-Mamba GPU rerun
is still required because the historical raw Spearman implementation did not
handle ties correctly.

### E2 — Robustness and falsification controls (must-have)

- label permutation;
- group-order permutation;
- identity routing;
- random scores with at least 100 draws;
- signed versus absolute contribution;
- class-conditional and patch-count-stratified results;
- check whether results survive removal of multi-slide patients.

### E3 — Context-conditioned correction (optional method extension)

Only if time remains, train a small score model on

`[h_g, mean(H), h_g-mean(H), h_g*mean(H)]`

using pairwise/listwise ranking of LOO contributions. Keep the backbone frozen,
split router training by patient, and evaluate once on the held-out fold. Apply
scores as bounded residual soft weights, not hard top-k. This directly tests
the diagnosed context bottleneck but is an optional extension, not the paper's
main claim.

Required controls: context-free score model, entropy, identity, random routing,
and parameter-matched MLP. Stop the method claim if it does not beat identity
and random under the same validation-only selection protocol.

## Submission schedule

- 2–4 Sep: E1 exports and five-fold statistical audit.
- 5 Sep: E2 controls and locked result table.
- 6 Sep: freeze claims, figures and abstract.
- 7–8 Sep: write/verify abstract; submit abstract before 9 Sep.
- 9–12 Sep: full draft in Springer CCIS format.
- 13–14 Sep: internal review, citation and leakage audit.
- 15 Sep: final PDF/checklist buffer.
- 16 Sep: full-paper deadline.

Official requirements: single-blind, maximum 12 pages excluding references,
Springer LNCS/CCIS format, PDF without page numbers.
