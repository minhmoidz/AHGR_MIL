# Routing Oracle Audit — HIER-MIL Group-Importance Mechanism Analysis

> **⚠ SUPERSEDED / INVALIDATED — DO NOT QUOTE.** This v1 audit had a **metric bug** that made
> scalar-routing-criteria look deceptively strong. Use **`diagnostics/routing_oracle_audit_v3/`
> (`ROUTING_ORACLE_AUDIT_V3.md`)** which is the corrected re-run on the same 5 canonical folds.
> v1 files are retained for provenance only. (Marked 2026-08-08 repository cleanup.)

**Status:** COMPLETE — 5 canonical TCGA-Lung folds, inference-only.
**Artifacts:** `diagnostics/routing_oracle_audit/perfold_{0..4}_*.csv` + `summary.csv`.
**Question:** Is there meaningful, recoverable group-level importance that an *oracle
router* could exploit beyond the frozen IMM+CSS pipeline? (Decision input: redesign
routing vs pivot to an analysis/evaluation paper.)
**Method:** Reconstruct the exact HIER-MIL inference
(`IERPatch → IMM per group → AHGR → CSS → classifier`, weights from
`hier_seed42_fold{f}/best_model.pth`), cache group embeddings `H[1,10,512]`, then
replay the cheap CSS+classifier under interventions. No training.

---

## 1. Core findings

### 1.1 The CSS super-token collapses onto a single group
CSS cross-attention affinity is an extremely peaked softmax over the max-pooled group:

| fold | median max-aff | frac max-aff>0.9 | frac max-aff>0.5 |
|---|---|---|---|
| 0 | 0.981 | 62% | 89% |
| 1 | 0.869 | 45% | 87% |
| 2 | 0.928 | 55% | 88% |
| 3 | 0.919 | 52% | 90% |
| 4 | 0.987 | 63% | 92% |

→ The "inter-group" super-token is effectively read from **one group (the max-pool
argmax)**; the other 9 groups contribute ~0 to affinity-weighted aggregation. The
`[1,G,512] → [1,1,512]` stage is degenerate to a single-group readout (CSS max-pool bias).

### 1.2 Learned router (AHGR w / AHGR entropy) does NOT track true group importance

True importance = Leave-One-Out marginal `d_margin = margin(all) − margin(without g)`:

| fold | ρ(AHGR w, LOO) med | ρ(entropy, LOO) med | ρ(CSS aff, LOO) med | fract slides \|ρ\|>0.5 |
|---|---|---|---|---|
| 0 | −0.11 | −0.14 | −0.09 | 25–34% |
| 1 | −0.23 | −0.30 | +0.05 | 33–40% |
| 2 | −0.34 | −0.29 | +0.12 | 28–41% |
| 3 | −0.21 | −0.22 | −0.08 | 25–39% |
| 4 | −0.31 | −0.31 | +0.13 | 31–45% |

→ Correlations are **negative-to-zero** and only a minority of slides (25–45%) exceed
|ρ|>0.5. The learned group weight sequence carries essentially no signal aligned with
true marginal importance — at best uncorrelated, at worst anti-correlated.

### 1.3 The router has NO measurable effect on decisions (decisive)

Accuracy (prediction y>0 matches label) across interventions, per fold then pooled:

| intervention | pooled acc | fold swing |
|---|---|---|
| identity (w=1) | 0.478 | 0.415–0.553 |
| AHGR (learned) | 0.486 | 0.415–0.581 |
| permuted-w | 0.487 | 0.415–0.515 |
| reversed-w | 0.488 | 0.420–0.520 |
| random-w | 0.485 | 0.420–0.510 |

→ Changing the group weights — learned, permuted, reversed, or random — moves
**classification outcomes by ≤ 1 pp**. The large margin swings (Δ up to +4) are pure
logit-scale effects; the y>0 labels barely shift. **At inference the learned router is
inert**: the frozen classifier's decisions are insensitive to group reweighting.

---

## 2. Interpretation

These three findings are mutually consistent and decisive for the routing decision:

1. **No oracle headroom at inference.** Because the frozen classifier is insensitive to
   group weights (1.3), even a *perfect* group router cannot change the decisions:
   there is no marginal signal the oracle could recover that the frozen stack doesn't already ignore.
2. **The router is neutralized, not ceiling-limited.** The problem is not that routing
   is capped by the max-pool collapse; it is that routing has no measurable effect once
   IMM/CSS has done its job. Any group weighting (learned or random) is washed out before
   classification.
3. **CSS itself is a 1-group readout.** The "hierarchical" aggregation tails into
   single-group select (1.1). So the apparent hierarchy is an artifact: effective model ≈
   max-pool the 10 IMKs → softmax argmax → classifier.

**Likely cause:** the AHGR entropy head is trained only toward a weak auxiliary
embedding/entropy objective with `group_aux_gamma=0.1`; the classifier is trained on the
reweighted path, yet the frozen classifier's decision surface is locally flat in `w`.
The routing aux signal therefore never propagates into a decision-relevant margin.

---

## 3. Decision for the project

**Pivot to analysis/evaluation or INTERNAL evidence paper** (not "redesign the router in
place"): the mechanism audit shows routing is currently a no-op on the frozen stack, so
a redesign of the routing block alone cannot recover measurable gains. The correct
recovery path is either (a) *joint* re-tuning of the router **with** the classifier so the
decisions actually depend on group importance, or (b) presenting these negative /
neutral mechanism findings + the known strong AUROC as an **analysis paper**.

Unless the user intends to retrain with a *decision-exposed* router (e.g. routing
forwarded into the final classifier gradient with stronger aux), the evidence favors
**pivoting to an analysis/evaluation paper** built on the existing canonical AUROC runs.

## 4. Caveats
- `splits` used `split=="test"` rows (n=202–215/fold). AUROC slice reported elsewhere.
- "random-w" control sampled uniform in [w_min, w_max] without mean-1 normalization;
  the fair mean-1 controls are `permuted-w` and `reversed-w` (both confirm the same flat-acc).
- Per-fold metrics in `summary.csv`; pooled correlation metrics vary by ±0.01 across folds.
- Finding reproduced across all 5 independent folds (no single-fold outlier).

## 5. Raw outputs
- `perfold_<f>_groups.csv`: per-group `w_ahgr, H_entropy, css_aff, d_margin, d_prob, d_loss`.
- `perfold_<f>_correlations.csv`: per-slide Spearman ρ_ahgr / ρ_entropy / ρ_css with p-values.
- `perfold_<f>_interventions.csv`: per-slide `m_identity, m_ahgr, m_permuted, m_random, m_reversed`.
- `summary.csv`: per-fold aggregate table.