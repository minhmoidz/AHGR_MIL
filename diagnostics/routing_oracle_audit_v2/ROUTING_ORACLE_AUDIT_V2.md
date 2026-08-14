# ROUTING-ORACLE AUDIT — CORRECTED v2 (post replay-fidelity gate)

**Status:** COMPLETE. Supersedes `ROUTING_ORACLE_AUDIT.md` (that file is retained only for
provenance; all of its numbers are **invalidated** by the metrics bug summarised in
`replay_debug.md`).

**Scope:** canonical TCGA-Lung, 5 folds, 1043 test slides, all five `hier_seed42_fold{f}`
checkpoints, slide-level.

**Fidelity gate (must-pass, prior step):**
- Path A (full canonical forward) == Path B (cached-H replay) **bitwise** on every fold
  (max |Δlogits| = 0.0, cosine = 1.0).
- Reproduced slide-level ACC per fold (0.907, 0.931, 0.903–0.909, 0.854, 0.924) and AUROC
  within 0.3–1.2% of the stored metrics; prediction agreement with stored `predictions.csv`
  = 100.00% (fold 0/1/3), 99.53% (fold 2/4). Residual differences are exactly the
  ≤0.5%-of-slides, |Δ logit| ≈ 2.2e-3 kernel nondeterminism already measured; they cannot
  explain any conclusion below (all interventions reuse the same replay path in the same
  process).
- v1's "~0.49 ACC / router inert / no oracle headroom / single-group collapse" is a
  *metric* bug (`m_true>0` == label test is not accuracy), not an architectural result.

---

## Headline verdict

**(B)-and-(C) with the evidence pointing at C as the binding constraint:**

1. **A group-importance signal EXISTS.** Leave-one-out (LOO) on the label-informed
   `m_true = zy − z_{1-y}` shows removing one group changes margin by mean 6.7
   (median 3.1) per slide; per-slide the top-1 group carries 47% of the L1 LOO spread.
   Groups are **not** interchangeable.
2. **The entropy router only PARTIALLY recovers that signal.** Mean
   |Spearman(AHGR-weight, LOO)| = 0.502, |ρ(entropy, LOO)| = 0.487, |ρ(CSS-affinity, LOO)| = 0.406;
   p<0.05 on ~36% of slides. It has real but imperfect alignment — the entropy map is not
   the margin-importance map.
3. **The scalar window CANNOT influence decisions.** Identity (drop AHGR) vs learned differs by
   ΔAUROC = 0.0033 and 1.15% predicate flips. Permuted / reversed / fully-random mean-1 maps
   leave AUROC at 0.927–0.930 (learned = 0.9325) and flips 1.4–2.4%. Even an "extreme"
   entropy-saturating window flips only 1.44%. **This is outcome C.**

Mechanically why: (i) the learned weights are near-identity (std 0.08–0.12, w_max/w_min ≈
1.3–1.4, occasionally 2.1); (ii) CSS is scale-invariant to a *global* factor (×0.5 / ×2 →
super-token cos 0.984 / 0.991), so the window communicates only a tiny *relative* spread that
the CSS softmax-attention already absorbs. The CSS attention is the effective router.

**Consequence for claims about the model:** "AHGR steering the MIL decision" is unsupported at
decision level; group reweighting is decision-inert even though group content is informative.
The ordering of outcomes is thus **C (interface-limited)**, with **B** a secondary imperfection
(the entropy map doesn't aim at margin-importance).

---

## 1. Datasets & evaluation setup

- Model: HIER-MIL = IERPatch → IMM (BiMamba) per KMeans group (G=10) → AHGR (mean-1) → CSS
  super-token → ClassMMILT. fp32 eval, no autocast, eval mode.
- Decisions: label-INDEPENDENT `m_pred = z1 − z0`, `argmax`. Label-informed `m_true` only for
  LOO / oracle diagnostics (upper bound).

---

## 2. Decision-sensitivity of the learned scalar window (Q3,Q5,Q6)

| intervention        | ACC  | AUROC(merged)   | AUPRC      | flip vs learned | mean |Δmargin| |
|---------------------|------|-----------------|------------|-----------------|------------------|
| identity (no window)| 0.908| 0.9292          | 0.9026     | 1.15%           | 3.00              |
| **learned (AHGR)**  | 0.908| 0.9325          | 0.9044     | —               | —                |
| permuted w          | 0.905| 0.9269          | 0.9015     | 1.44%           | 5.20              |
| reversed w          | 0.907| 0.9256          | 0.9001     | 1.44%           | 5.30              |
| random mean-1       | 0.901| 0.9300          | 0.9044     | 2.40%           | 18.9              |

- Random-mean-1 (fair control) is **indistinguishable** from the learned window for ranking
  (AUROC 0.930 vs 0.933). Permuting or reversing the learned weights barely moves anything.
- `fig_interventions.png`.

→ The learned window has essentially **zero decision leverage**; the "reweighting" it applies
is inside the AUROC noise and 1–2% of flips.

## 3. Group-importance signal (Q1,Q8)

| quantity | value |
|----------|-------|
| mean \|Δ m_true\| when top group removed | 6.70 |
| median \|Δ m_true\| | 3.12 |
| top-1 share of L1 LOO spread (mean) | 0.466 |
| slides with ≥1 group \|Δm_true\| > 5 | 37.9% |
| slides with ≥1 group \|Δm_true\| > 3 | 50.9% |

`fig_group_het.png`. Signal exists and is heterogeneous across groups — not zero, not uniform.

## 4. What the router & attention see (correlations, Q2, Q4)

| Spearman with LOO Δm_true | mean |ρ| | p<0.05 slides |
|------|-----------------|----------------|
| AHGR weight  | 0.502  | 36% |
| entropy H  | 0.487  | ~36% |
| CSS softmax-affinity on reweighted tokens | 0.406 | ~30% |

- The entropy head correlates with LOO-importance *moderately* — so the router is not blind,
  but it is not margin-aligned either (it selects *high-entropy* groups, not
  *module-important* groups).
- `fig_correlations.png`, `routing_correlations.csv`.

## 5. CSS top-k ablation (Q7 — "single-group collapse" REVISED)

| kept set (by CSS affinity) | cos(sf_k, sf_full) | L2Δ | mean |Δmargin| |
|---------|----------|----------|------|
| TOP1  | 0.581 | 97.1 | 19.1 |
| TOP2  | 0.596 | 81.8 | 13.4 |
| TOP3  | 0.599 | 79.9 | 10.4 |
| BOTTOM1 | 0.375 | 101.2 | 15.7 |

No single-group collapse: dropping groups changes the CSS super-token materially
(cos 0.58 ≠ 1.0), and the BOTTOM group matters about as much. The decision-margin behaviour
(agree_full in `css_topk_ablation.csv`) also degrades smoothly. The earlier v1 claim of
collapse is refuted.

## 6. Oracle & sufficiency (Q8,Q9,Q10) — interface runs out before signal does

Margins from subset-only CSS (recomputed classifim on the kept groups):

| subset (kept groups) | acc (m_true>0) | AUROC(m_true) | notes |
|--------|----------------|---------------|-------|
| oracle TOP-1 (LOO-ranked) | 0.510 | 0.812 | informative margin but argmax off by +shift |
| oracle TOP-3 | 0.500 | 0.865 | most discriminative subset reached |
| oracle TOP-5 | 0.498 | 0.843 | |
| ahgr-TOP1 | 0.568 | 0.664 | |
| css-TOP1 | 0.574 | 0.704 | |
| full (all groups, learned) | 0.908 | 0.933 | reference |

- The TOP-k oracle reaches AUROC≈0.86 (used as m_true) — a real latent signal — yet *no
  scalar-window assignment* can produce the "keep-only-top-k" structure; windows are scales,
  not selectors. Removing top-1 / bottom-1 / random groups changes margin statistics but
  leaves acc ~0.48–0.49: even dropping the right group can't recover decisions.

Conclusions: the interface (scalar weighting) is *structurally* unable to express the
k-influence that exists; only a *structural* "keep k / drop k" operator manages it — and even
that (with oracle) does not exceed the full model's decisions, so there is no dense "one
group decides".

## 7. Decision exposure (Q9)

| pattern | flip rate | AUROC |
|---------|-----------|-------|
| learned      | 0.0%  | 0.9325 |
| moderate (α=1.0β=0.4) | 0.48% | 0.9335 |
| strong (α=1.8β=0.8)   | 1.05% | 0.9348 |
| extreme (α=3.0β=1.0, saturates) | 1.44% | 0.9344 |

Reading the whole allowed window (w∈[0.5,2.0]) at maximum entropy spread changes only
1.4% of decisions. `decision_exposure.csv`.

## 9. Why the interface fails: window magnitude + CSS invariance

- Learned mean weight std = 0.08–0.12; w_max/w_min ≈ 1.3–1.4 (rare 2.1). Entropy spread
  0.18–0.35 → the mapping sits at the flat centre of the [0.5,2.0] clamp (`ahgr_weight_stats`
  + `summary_v2.json → ahgr_magnitude`).
- CSS uniform-scale invariance: reweighting by ×0.5 / ×2 leaves super-token cosine 0.984/0.991
  (identity 0.80). So CSS softmax-attention renormalises any *global* scale; only the *relative*
  tiny spread survives, and that is what the decision is insensitive to (`norm_check.csv`). Code
  confirms no LayerNorm exists between AHGR output and CSS input; the invariance is from the
  softmax/affinity structure and the classifier's linearity in scale.

## 9. Figures
Figures are in `figures/`:
- `fig_interventions.png` — decision-sensitivity blocks (ACC, flip rate, |Δmargin|).
- `fig_correlations.png` — histograms of selector↔LOO Spearman ρ.
- `fig_css_topk.png` — CSS super-token cosine/Δmargin vs kept-set size.
- `fig_group_het.png` — LOO max-|Δ| and top-1 share.
- `fig_oracle.png` — oracle/AHGR/CSS/random sub-selection sufficiency.
Generated by `diagnostics/scripts/plot_audit_v2_figs.py`.

## 10. Revised outcomes vs the original question

| Hypothesis | v2 verdict | Evidence |
|---|---|---|
| (A) no group signal | **REJECTED** | LOO |Δ| 6.7/3.1; correlations 0.4–0.5 |
| (B) signal but entropy-fails | **PARTIAL** (alignment real, but B is not the binding constraint) | ρ=0.50, p<0.05 on ~36%; entropy≠margin map |
| (C) signal but scalar interface can't influence | **SUPPORTED — binding** | flips 1–2% any window; AUROC-insensitive; window |w|≈identity; uniform-scale-invariance |
| (D) both absent | rejected | evidence of signal | |

**Bottom line.** Groups in this WSI model carry real, heterogeneous importance (LOO) and the
CSS attention already uses it. The entropy-AHGR reweights groups with a small, near-identity
window whose size and effect are far below the AUROC noise; the layer provides essentially no
causal influence over the decision. Any claim that "the group router steers the MIL decision"
is unsupported at slide level with these checkpoints. If a *routing* benefit is desired, a
structural (compressive) or different-sensitivity (e.g. margin-targeted) controller — not
scalar weighting — is required.

## What to do next (recommended ordering)
1. Patient-level metrics on the replayed (slow) Path-A logits to confirm the ~0.91 ACC / ~0.94
   AUROC reference — presently only slide-level holds.
2. Optionally run the same audit on the AHGR-only and IER-only variants for module isolation.
3. If a routing benefit is really wanted: implement a *structural* top-k version of the group
   controller (sparse keep/kill, `w∈{0,1}`), and re-measure the same intervention suite; the
   scalar-window route is demonstrably decision-inert.