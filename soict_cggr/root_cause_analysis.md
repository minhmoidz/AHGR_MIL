# ROOT CAUSE ANALYSIS — CGGR + JODGS Failures (2026-09-01)

## 1. Evidence summary

| Attempt | Method | ρ(score, oracle δ) | k=3 AUROC | vs random | Verdict |
|---------|--------|-------------------|-----------|-----------|---------|
| AHGR baseline | entropy reweighting | −0.257 (signed) | 0.8629 | < random | Anti-aligned |
| CGGR (phi_topk) | MLP on content stats → predict LOO margin | 0.079 | 0.9248 | ≈ random | Weak surrogate |
| CGGR v1 (trained) | phi_topk + router-integrated retraining | — | val_best 0.871 | < AHGR 0.917 | Failed to beat baseline |
| JODGS (proxy) | s_g = weighted distance-to-mean | 0.414 | 0.8373 | < random 0.921 | Aligned but bad selection |

## 2. Root cause decomposition

### H1: Content statistics cannot predict joint-context importance (CONFIRMED)
- ρ(phi_topk, oracle δ) = 0.079 — near zero.
- Group LOO marginal δ_g depends on the CSS aggregation's response to the JOINT
  surviving-group configuration, which no per-group frozen-content statistic can
  capture.
- **Structural information bottleneck — cannot be fixed by a better regressor.**

### H2: Distance-to-mean as a selection score = outlier detector (CONFIRMED)
- s_g = weighted distance-to-mean has ρ=0.414 with oracle δ — good alignment
  because distance-to-mean IS approximately the marginal under the CSS mean.
- BUT s_g top-k AUROC = 0.837 vs random 0.921 — WORSE than random.
- **Reason: distance-to-mean selects OUTLIER groups (far from the weighted
  centroid). Removing an outlier group changes the representation but does NOT
  hurt classification, because the classifier learned to ignore outliers during
  training with all groups present.**
- Fundamental mismatch: the quantity the score measures (representation change)
  ≠ the quantity needed for classification (decision-relevance).

### H3: Frozen-model evaluation of top-k selection is ILL-POSED
- The model (classifier + CSS) was trained on ALL groups (with AHGR reweighting
  keeping all groups). Removing groups changes the input distribution.
- The classifier does not know how to handle a subset of groups. Even ORACLE
  selection (true δ_g) does not convincingly beat random on the frozen model
  (oracle 0.906 vs random 0.921 at k=3 in the JODGS probe).
- **The proper evaluation requires the model to be RE-TRAINED with the selection
  in the loop. But a poor initial score means poor initialization for training.**

### H4: The chicken-and-egg problem of group selection
- Need good selection to train the classifier → need trained classifier to know
  what good selection looks like.
- Static scores (entropy, content-stats, distance-to-mean) all fail to beat
  random because they are computed from the group's own properties, not from
  the joint decision-relevance.
- **The only way to break this cycle: end-to-end training where the selection
  mechanism is jointly optimized with the classifier from scratch (not warm-start
  from AHGR), so the model learns to cooperate with the selection.**

## 3. Implications for future directions

### What DOES NOT work (avoid):
1. Per-group frozen-content stats to predict importance — structural bottleneck
2. Distance-to-mean / outlier detection as selection score — not decision-relevant
3. Any static scoring + top-k on a model trained without selection
4. Warm-start from AHGR then route with different selection — distribution shift

### What MIGHT work (but speculative):
1. **End-to-end differentiable selection trained from scratch** (not warm-start).
   The model AND selection learn together, so the classifier adapts to selected
   subsets. This is what JODGS proposed but with a weak score initialization.
   Score initialization matters — needs a better initial score or curriculum.
2. **Soft selection (weighted attention, not hard top-k)**. Hard top-k is
   unstable; soft reweighting with Gumbel-Softmax during training, then
   harden at inference. This is closer to the original AHGR but with a
   LEARNED weight (not entropy heuristic).
3. **Reinforcement learning / policy gradient** for selection. The selection
   is a discrete action; REINFORCE or similar could optimize it.
4. **Abandon selection entirely** and focus on a different problem.