# paper_brief.md — CGGR (SOICT 2026)

> Stage 1 artifact. Raw idea from idea-spark run `ideaspark_run/wsi-mil-learned-routing/`
> (Phase 4 cards: `idea.std.en.md`, `idea.detail.en.md`).

## Problem statement

In hierarchical Mamba-based multiple-instance learning (MIL) for whole-slide
image (WSI) classification, group selectors score each tissue group using a
statistic computed from the model's own internal state (attention, gating, or
entropy). Such within-model statistics cannot distinguish "a group the model is
uncertain about because it is uninformative" from "a group the model is
uncertain about because it holds decisive but contested evidence". In our
GMMamba baseline this fails concretely: the entropy-guided hard group
reweighting (AHGR) router is anti-aligned with true group importance
(Spearman ρ ≈ −0.255, negative on 69.6% of slides); entropy-based top-k
selection is worse than random; an oracle selecting groups by true measured
contribution recovers ≈ +0.02 AUROC.

## Proposed approach

Define group importance causally as the leave-one-out (LOO) marginal
contribution δ_g = |l(x) − l(x₋g)| (absolute change in the positive-class bag
logit when group g is removed). Train a lightweight MLP φ(z_g) to predict δ_g
from group-content features z_g = [mean, max, std] of the frozen instance
embeddings — deliberately excluding all uncertainty statistics (causal
separation). At inference, φ replaces the entropy score: hard-select the top-k
groups by s_g = φ(z_g) before the Mamba scan, then re-train the aggregator head
with the router in the loop and re-calibrate φ once against fresh margins.

## Primary falsifiable claim (HYP-CGGR-001)

On TCGA-NSCLC (LUAD vs LUSC), 5-fold patient-stratified CV, the φ-router
(a) achieves positive alignment ρ(s_g, δ_g) > 0 where AHGR measured ≈ −0.255,
and (b) improves mean slide AUROC over the entropy-AHGR baseline, approaching
the oracle top-k ceiling (≈ +0.02 AUROC), with the label-permutation negative
control returning AUROC to baseline.

## Target dataset(s)

- Primary: TCGA-NSCLC (LUAD vs LUSC), canonical 1043-slide split
  (`splits/canonical/TCGA-Lung/`), UNI2-h 1536-D features.
- Replication: TCGA-RCC and CAMELYON16 (fold 0–1 first to fix protocol).

## Target baselines

- AHGR (entropy router) — our own baseline (must re-run on canonical split).
- Control arms: label-permutation φ, entropy-input φ, oracle δ_g, random-k.
- Prior-art reference (related work): MoEMambaMIL, AEM, Cluster-Level Sparse
  MIL, BagShift, Rényi attention-entropy pruning, DTFD-MIL, MambaMIL+.

## Primary metric

Slide AUROC (5-fold mean ± std). Secondary: alignment ρ(s_g, δ_g),
patient-level AUROC, k-sweep curve.
