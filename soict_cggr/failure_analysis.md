# FAILURE ANALYSIS — CGGR (Post-mortem, 2026-09-01)

## Question: Why did CGGR not recover the oracle headroom?

## Evidence recap
- Oracle δ_g top-3 = 0.9432 vs full 0.9183 (+0.025) — the SIGNAL exists.
- phi_topk alignment ρ(φ(z_g), δ_g) = 0.079 (concat) — surrogate alignment is WEAK.
- phi_topk beats random at k=1,2,7; ties/loses at k=3,5 (default k=3).
- CGGR v1 router-integrated training (fold 0, warm-start): val_best 0.871 vs AHGR 0.917.

## Hypothesized root causes (ranked)

### H1 — δ_g labels are zero-heavy / sparse
LOO marginal contribution: most groups in a slide have near-zero effect on the
bag logit; only 1-3 "support" groups carry the signal. A regression/BCE target
that is ~70-90% zeros makes the surrogate default to "predict nothing
important", so its ranking is only slightly better than random.
- Evidence FOR: entropy top-1 L1 share ~0.47 (audit); oracle top-3 dominates.
- Fix (if pursued): rank loss / listwise loss, or predict relative contribution,
  or target top-1 only.

### H2 — Content features (mean/max/std of frozen embeddings) carry weak signal
δ_g depends on how a group interacts with the classifier decision boundary,
which is a function of ALL groups jointly (CSS aggregation). Group-level
summary statistics of frozen pre-extracted embeddings may not encode the
"how much would removing this group change the logit" quantity.
- Evidence FOR: raw_instance_stats ρ=0.04, H_embedding_stats ρ=-0.013 (both weak).
- This is a fundamental information bottleneck: the quantity to predict is a
  function of the joint group configuration, not per-group content alone.

### H3 — Distribution shift in router-integrated training
Warm-start from AHGR then route top-k changes the input distribution to CSS
(top-3 vs all-10 + reweighting). The head must re-learn; with a weak surrogate
the re-learned solution is not better than the entropy baseline. The
re-calibration round (Phase C) was intended to fix this but the v1 training
already signaled the surrogate is not strong enough.

### H4 — k=3 is a hard operating point
At k=3 the 2nd/3rd group choices are noisy (small δ_g differences), so top-3
selection is dominated by noise regardless of surrogate. The oracle also peaks
at k=3; below/above it the headroom shrinks.

## What this means
- The DIAGNOSIS (entropy anti-aligned + oracle headroom) is robust and novel.
- The SURROGATE approach as designed (content-stat MLP → top-k) does not cross
  the threshold needed to beat random at the default k. This is a genuine
  negative result for the "predict LOO margin from frozen content stats" idea.
- NOT caused by a bug in the pipeline (smoke/probe/feature-abl all consistent,
  oracle ceiling reproduced).

## Decisions for next idea (avoid repeating)
1. Do NOT use per-group frozen-content summary stats to predict joint-context
   importance — H2 is a structural bottleneck.
2. Do NOT hinge on beating random-k at a single k — report k-sweep honestly.
3. The anti-alignment finding is real; a fix must change what the router
   OPTIMIZES (end-to-end), not add a separate predictor.
