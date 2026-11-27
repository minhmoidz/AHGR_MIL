# Dialectical Adversarial Critique — HYP-CGGR-001

## Role: Research Analyst (Adversarial Phase)

---

```yaml
prior_failure: >
  Three directly relevant prior failures found:

  (1) [MoEMambaMIL, 2026-03] — Learned MoE routing for Mamba-based WSI-MIL was
  shown to collapse: the router assigned most patch-instances to a single expert,
  reverting to a near-single-pathway solution and defeating the purpose of
  learned routing. The authors used entropic OT regularization to mitigate this,
  but noted that learned routing without explicit capacity constraints collapses
  on gigapixel WSIs. This is the closest architectural analogue to HYP-CGGR-001's
  learned MLP group router: both attempt to learn a selection/routing policy from
  content features, and both face the risk that the learned scores degenerate
  (collapse to uniform, or collapse to a single group) rather than producing
  meaningful importance ordering.

  (2) [Learnable Token Sparsification, 2026-06 (arXiv:2606.08641)] — A learned
  scorer for token importance in gigapixel WSI vision-language models was found
  to make selection errors that drop critical tiles. The Hard Top-K threshold
  (fixed at 32 tokens) and the scorer's imperfect importance estimates caused
  clinically meaningful tissue regions to be pruned, with performance degradation
  on unseen tissue types. This directly parallels the risk in HYP-CGGR-001 that
  φ(z_g) makes top-k selection errors from noisy group-statistic features.

  (3) [ADMIL, 2025-08 (arXiv:2608.22066)] — A PriorNet was trained to predict
  teacher attention scores for selective foundation-model inference. The learned
  PriorNet's fidelity to the teacher attention depended on the teacher quality,
  and top-K selection errors dropped critical tiles. The gap between the learned
  selector and the oracle selector was non-negligible, and the authors found no
  guarantee that the learned selector converges to the oracle. This is directly
  analogous to HYP-CGGR-001's attempt to learn δ_g from group statistics: the
  learned φ(z_g) may never reach oracle δ_g quality.

  (4) [Cluster-Level Sparse MIL, 2025-09 (arXiv:2509.11034)] — Cluster-based
  instance selection for sparsity in WSI-MIL required a fixed global K cluster
  count and assumed cluster separability that does not hold in real heterogeneous
  tissue. Instance selection based on cluster membership suffered from
  mis-assignment errors. This is relevant because HYP-CGGR-001 operates on groups
  (clusters), and the quality of the learned importance prediction depends on the
  quality of the group assignments.

condition_violation: >
  Five conditions required by the mechanism may not hold:

  (1) Non-stationary LOO targets after head re-training. The MLP φ(z_g) is
  trained to predict δ_g computed from the current classifier. After φ(z_g) is
  deployed and the classifier head is re-trained, the δ_g values change because
  the LOO marginal contribution depends on the classifier. The MLP's predictions
  are now aligned with δ_g from the old classifier, not the new one. Unless an
  iterative training loop is used (not stated in the hypothesis), the router
  scores are stale relative to the classifier they route for.

  (2) Frozen-embedding informativeness for δ_g prediction. The MLP uses only
  group-level statistics (mean/max/std of frozen instance embeddings, plus
  "causal separation"). If the frozen embeddings (pre-trained feature extractor)
  do not encode the information needed to predict a group's marginal contribution
  to the classifier, the MLP has no chance of learning meaningful δ_g estimates.
  This is especially concerning because δ_g depends on the interaction of groups
  (the classifier's decision boundary), which group-level statistics of frozen
  features cannot capture.

  (3) Data scale for learning δ_g. TCGA-NSCLC has ~1000 slides. After 5-fold
  patient-stratified split, each training fold has ~800 slides. The MLP must
  learn to predict a continuous value (δ_g) from group statistics across this
  modest number of slides. This is a small-data regime for training a regressor
  on a noisy target, with high risk of overfitting to idiosyncratic patterns.

  (4) Group count per slide and LOO stability. The LOO computation δ_g requires
  recomputing the classifier prediction N_g times per slide (where N_g is the
  number of groups). If N_g is small (e.g., 3-5 groups), the LOO delta is a
  noisy estimate of group importance. If N_g is large, the computational cost of
  computing the oracle δ_g (positive control) is prohibitive, and the MLP must
  generalize across many group configurations.

  (5) The "causal separation" feature is not defined in the hypothesis.
  If this feature is not computed or is identical to the entropy statistic
  (which AHGR uses), the MLP may simply re-learn the entropy-based routing,
  making the comparison with AHGR circular. The hypothesis acknowledges this
  risk with the "entropy-input φ" control, but does not guarantee that causal
  separation is actually distinct from entropy in practice.

alternative_explanation: >
  If the experiment returns a positive AUROC result (≥ +0.5 pp over AHGR), at
  least four alternative explanations must be ablated:

  (1) Regularization from the MLP auxiliary objective. Adding an auxiliary
   regression loss (MSE between φ(z_g) and δ_g) acts as a regularizer on the
   group representations, independent of whether φ(z_g) actually learns
   meaningful importance scores. The regularizer could improve generalization
   by smoothing the group representation space. Ablation: train the model with
   a random-target auxiliary loss (predict shuffled δ_g) — if AUROC also
   improves, the mechanism is regularization, not learned importance.

  (2) Implicit bag-level augmentation from top-k selection. Selecting a
   different subset of groups per slide (via the learned top-k) creates a
   different "bag view" at each forward pass. This is equivalent to a form of
   dropout or bag-level augmentation that may improve generalization
   independently of the specific selection criterion. Ablation: compare with
   random top-k selection — if random top-k also beats AHGR, the improvement
   is from selection-induced augmentation, not from learned importance.

  (3) Feature-selection effect of top-k (trivial noise reduction). The AHGR
   baseline is anti-aligned (ρ ≈ −0.255), meaning its top-k selection is worse
   than random. Any mechanism that avoids this anti-alignment — even a
   poorly-learned one — will trivially improve over AHGR by not being
   anti-correlated with importance. The minimum meaningful improvement is thus
   against random-k, not against AHGR. The hypothesis acknowledges this
   (random-k floor), but the improvement over AHGR may be entirely due to
   removing the anti-alignment, not due to positive alignment.

  (4) Baseline under-tuning. The AHGR router uses a fixed entropy-statistic
   formula with no learned parameters. The MLP φ(z_g) has learnable parameters
   (even if few). The comparison is thus a learned router vs. a fixed-statistic
   router, which is an unfair comparison in terms of expressivity. The
   improvement may come from the MLP's learnable capacity, not from the specific
   δ_g supervision. Ablation: train an MLP with the same architecture but with
   the entropy statistic as the target — if this also improves over AHGR, the
   improvement is from learnable capacity, not from δ_g supervision.

fatal_flaw: >
  FATAL FLAW FOUND: Non-stationary oracle — the δ_g values are a function of
  the classifier, which changes after the router is updated. The positive
  control ("oracle δ_g → ≈ +0.02 AUROC") is computed from the AHGR model's
  classifier. After the router is replaced with φ(z_g) and the head is
  re-trained, the new classifier's δ_g values will differ from the oracle δ_g
  used to train φ(z_g). The oracle δ_g computed from the AHGR model is not
  necessarily the optimal routing target for the new model. This means:

  (a) The +0.02 AUROC oracle ceiling may not be achievable under the new
      classifier (the true ceiling may be lower or higher).

  (b) The MLP is trained to predict δ_g values that are stale after the
      classifier is re-trained.

  (c) The label-permuted negative control only tests whether φ(z_g) learns
      the correct δ_g mapping for the AHGR classifier, not for the
      re-trained classifier.

  Without an iterative training loop (alternating between updating φ(z_g) and
  re-training the classifier), the experiment's results are uninterpretable: a
  positive result could come from the new classifier benefiting from a different
  routing pattern that happens to correlate with the stale δ_g, and a negative
  result could come from the stale δ_g being a poor target for the new
  classifier.
```

---

## Summary

**Prior failure**: Found four papers. MoEMambaMIL (2026) reports learned MoE routing collapse for Mamba-based WSI-MIL; Learnable Token Sparsification (2026) shows learned importance scorers drop critical tiles; ADMIL (2025) shows learned PriorNet attention prediction has fidelity gaps vs. oracle; Cluster-Level Sparse MIL (2025) shows cluster-based selection errors from non-separable tissue.

**Condition violations**: Five identified. The most critical: (1) stale LOO targets after head re-training (non-stationary oracle), (2) frozen embeddings may not encode group interaction information needed to predict δ_g, (3) TCGA-NSCLC data scale (~800 slides/train fold) is small for learning a noisy regression target, (4) LOO stability depends on group count per slide, (5) "causal separation" feature is undefined and may be indistinguishable from entropy.

**Alternative explanations**: Four ablation targets. (1) Regularization from the auxiliary MLP loss, not from learned importance. (2) Implicit bag-level augmentation from top-k selection. (3) Trivial improvement from removing AHGR's anti-alignment (not from positive alignment). (4) MLP's learnable capacity, not δ_g supervision.

**Fatal flaw**: YES — Non-stationary oracle. The δ_g targets are computed from the AHGR classifier, but after the router is replaced and the head re-trained, the new classifier's δ_g values differ. The MLP's predictions are stale. Without iterative training, results are uninterpretable regardless of direction.