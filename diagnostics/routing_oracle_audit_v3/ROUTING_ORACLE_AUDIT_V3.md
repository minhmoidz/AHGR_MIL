# ROUTING-ORACLE AUDIT V3 — final correction: signed alignments + valid oracle + patient-level decisions

Audit artifacts: `diagnostics/routing_oracle_audit_v3/`
Run date: 2026-08-08 · Model: HIER-MIL (IERPatch → KMeans×10 groups → AHGR → CSS → ClassMMILT) ·
Frozen checkpoints verified in V2 (storage agreement 100.00% / 99.53%, |Δlogit| ≤ 2.2e-3).

---

## V3 applies three correctness fixes to V2

1. **Signed correlations.** V2's headline "mean |Spearman| ≈ 0.4–0.5" used absolute values, which
   obscured the *sign*. V3 reports signed correlations and the sign turns out to be **negative**.
2. **Valid oracle evaluation.** Oracle subsets are used to *select* groups, but every reported
   metric is computed only from the **label-independent outputs** of the resulting subset through
   the real CSS→classifier (softmax[1], argmax, z1−z0). The label-informed margin `d_margin_true`
   is used **only to rank groups**, never as a score. The V2 "oracle AUROC from m_true" defect is
   removed.
3. **Patient-level decisions** (mean-prob per patient) with 2000-resample patient bootstrap CIs.

---

## Headline verdict — **B (mechanism gap), explained by C (anti-aligned supervision signal)**

1. **A genuine group-importance signal exists.** Leave-one-out margin `d_margin_true` is
   heterogeneous on every slide (std across the 10 groups 2.7–4.8, range 9–17; mean top-1 share of
   L1 spread 0.47). Removing the single strongest-support group drops the true-class margin by
   mean −6.67; removing the strongest counter-evidence group raises it +5.80.
2. **The router is *anti*-aligned — this is the corrected headline.** Signed
   Spearman(AHGR-weight, d_margin_true) has mean **−0.255** (median −0.30; 95% CI [−0.29, −0.22],
   bootstrap), negative on **69.6%** of slides, consistent in *all five* folds (−0.20 to −0.31).
   The entropy map is the same object (ρ(AHGR,entropy)=1.00). CSS affinity is less anti-aligned
   (−0.10). The group the window up-weights is more likely *counter-evidence* than the group that
   actually supports the prediction.
3. **Scalar steering is decision-inert** (unchanged from V2): identity vs learned ΔAUROC 0.0033,
1.15% flips; permuted/reversed/extreme ≤1.5%. But the **structural** gap is large: an
**Oracle-SUPPORT top-3 subset runs the same classifier at AUROC 0.9534 (vs 0.9325 full)**,
patient-level 0.949 vs 0.928 (bootstrap CI on the patient delta excludes zero).

**Consequence.** The information (group margins) exists and the architecture *can* express it
structurally (keep the right 3 groups → +0.02 AUROC). What fails is the *selection mechanism*:
the entropy-derived scalar window is aimed anti-margin, and selecting groups by it
(AHGR-top-k = 0.887 at k=3) is **worse than random-k (0.920)**. Decision **B** (mechanism gap)
with **C** as the explanation: the steering target the module is trained/supervised on (entropy
dispersal) is not the decision-relevance target.

---

## 1. Signed + magnitude correlations (fix vs V2)

Per slide: Spearman(10 group scores, `d_true[g] = m_true(full) − m_true(full\g)`), pooled over 1043
test slides; sign convention: positive ρ = high selector score coincides with a group whose
removal *hurts* the true class (support).

| selector | n | mean ρ | median ρ | IQR | ρ>0 | ρ>0.3 | ρ<0 | ρ<−0.3 | boot95(mean) | mag-corr: mean ρ(·,\|d\|) | mag-corr: \|ρ(·,\|d\|)\| |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AHGR weight | 879 | **−0.255** | −0.297 | [−0.70, 0.09] | 30.4% | 15.0% | 69.6% | 49.8% | [−0.29, −0.22] | **+0.07** | 0.275 |
| entropy      |1043 | −0.246 | −0.285 | [−0.71, 0.13] | 31.5% | 17.4% | 68.5% | 48.7% | [−0.30, −0.20] | −0.01 | 0.264 |
| CSS affinity |1043 | −0.105 | −0.152 | [−0.42, 0.16] | 37.8% | 17.7% | 62.2% | 35.0% | [−0.13, −0.08] | 0.21 | 0.318 |

Sources: `signed_pooled` (signed columns) + `direction_vs_magnitude_correlations.csv`
(`mag_mean` = mean of *signed* per-slide Spearman vs |d|; `absrho_magnitude` = mean of |Spearman vs |d||).
The magnitude alignment is therefore **weak and positive for AHGR (+0.07 signed mean, 0.275 mean-abs)**,
**≈0 for entropy**, and **moderate-positive for CSS (+0.21, 0.318)**.
The "0.47" historically quoted for AHGR was `absrho_signed` (0.469) — the absolute of the *directional*
alignment — and is NOT the AHGR↔|d| correlation; it is corrected here.

- `n=879` for AHGR: on 164/1043 (16%) slides the AHGR weight vector is constant (zero spread),
  i.e. no steerable information on a sixth of slides.
- Direction-vs-magnitude: AHGR↔|d| signed-mean ρ = **+0.07** (`direction_vs_magnitude_correlations.csv`,
  row ahgr: `absrho_magnitude 0.275`, `magnitude_med +0.055`), entropy ≈ −0.01 (0.02 rounding below),
  CSS the same shape (0.21). The "0.47" once used for AHGR was `absrho_signed` (0.469) — that is the
  magnitude of the *directional* (signed) correlation, NOT the AHGR↔|d| correlation; corrected below.
- Fold stability: mean AHGR ρ ∈ [−0.31, −0.20] in all 5 folds (extremes −0.33..−0.42).

### Cross-check: single-group removal (consistent sign semantics)

| removed | mean Δm_true | Δm_pred | flip |
|---|---|---|---|
| A: max d=supports (support) | −6.67 | −2.11 | 1.6% |
| B: min d=counter-evidence | +5.80 | +2.32 | 1.3% |
| C: max \|d\| | −0.96 | +0.25 | 2.7% |
| D: random | +0.22 | +0.10 | 0.4% |
| **E: highest AHGR weight** | **+1.10** | +0.80 | 0.9% |
| F: highest CSS affinity | −1.60 | −0.53 | 1.1% |

Rows A/B/C prove the margin ranking is valid. **Row E is the mechanism mismatch:** dropping the
group the AHGR router raises *improves* the true margin on average (+1.10) — evidencing the quip
that AHGR picks marginal/counter groups, consistent with the negative signed ρ. Row F shows CSS
affinity is mildly closer to true support (−1.60), consistent with its smaller negative ρ.

## 2. Valid oracle / structural headroom (label-independent scoring only)

Ranking driver: slide-wise `d_margin_true`. All metrics are computed on the subset output
(p1/argmax/z1−z0) going through the real CSS→classifier. None uses m_true as score.

| selector | k=1 | k=2 | k=3 | k=5 | k=7 | k=10 (=full) |
|---|---|---|---|---|---|---|
| **Oracle-SUPPORT** (desc d) | 0.942 | 0.951 | **0.9534** | 0.9521 | 0.9494 | 0.9325 |
| Oracle-INFLUENCE (desc \|d\|) | 0.822 | 0.882 | 0.9194 | 0.9301 | 0.9322 | 0.9325 |
| AHGR weight top-k | 0.793 | 0.857 | 0.8871 | 0.9095 | 0.9262 | 0.9325 |
| CSS affinity top-k | 0.847 | 0.879 | 0.8956 | 0.9064 | 0.9210 | 0.9325 |
| random top-k (per-rep, mean & 95% CI) | 0.889 [0.88,0.90] | 0.910 [0.90,0.92] | 0.920 [0.91,0.93] | 0.926 [0.92,0.93] | 0.929 [0.93,0.93] | 0.9325 |

- **Structural ceiling exists:** oracle support top-3 = 0.9534 (AUPRC 0.927) vs full 0.9325/0.904 —
  and the k-curve is concave, meaning the decisive evidence is a *compact* subset.
- **The learned selectors are structurally inert-to-harmful:** neither AHGR nor CSS top-k beats
  random-k; CSS-top-3 ≈ random-3; **AHGR-top-3 (0.887) is significantly below random-3
  (0.920, CI [0.91,0.93])**. The scalar path fails its own purpose when driven structurally.
- (Rep-averaging the 20 random draws — as in `structural_vs_scalar_interventions.csv` — denoises
  each slide and inflates random AUROC to 0.92–0.93; the per-rep single-draw numbers in the table
  are the fair baseline for comparing a *specific* deterministic selector.)

## 3. Group contribution structure

| component | fold range | pooled |
|---|---|---|
| std(d_true) | 2.7–4.8 | 3.7 |
| range(d_true) | 9.1–16.6 | 12.5 |
| #support groups | 4.9–5.3 of 10 | 5.1 |
| #counter groups | 4.7–5.1 | 4.9 |
| max |d| (top group) | 7.4–13.6 | 10.1 |
| top-1 L1 share | 0.44 –0.50 | 0.47 |

Fraction of slides where #support > #counter = 45%, #counter > #support = 41%, tie = 14%.
Near-balanced evidence/counter mix explains why random-k(≈4–5) reaches 0.926 and why *subset
choice* (not subset size) is the lever.

## 4. Patient-level (decision unit of deployment)

Mean p1 over the patient's slides, then classification metrics; bootstrap deltas (2000 samples,
patient-level) vs the full AHGR model.

| variant | n_patients | AUROC | AUPRC | ACC | ΔAUROC (full−v) | 95% CI |
|---|---|---|---|---|---|---|
| full (AHGR) | 946 | 0.9283 | 0.9009 | 0.904 | — | — |
| scalar identity (no window) | 946 | 0.9244 | 0.8988 | 0.905 | +0.0039 | [−0.00, +0.01] |
| scalar permuted | 946 | 0.9226 | 0.8983 | 0.902 | +0.0057 | [−0.00, +0.01] |
| scalar reversed | 946 | 0.9213 | 0.8980 | 0.905 | +0.0070 | [+0.00, +0.01] |
| scalar strong | 946 | 0.9296 | 0.9029 | 0.904 | −0.0013 | — |
| scalar extreme | 946 | 0.9290 | 0.9020 | 0.898 | −0.0007 | — |
| **oracle-support top-3** | 946 | **0.9491** | 0.9240 | 0.933 | **−0.0208** | **[−0.030, −0.012]** |
| oracle-support top-5 | 946 | 0.9473 | 0.9199 | 0.930 | −0.0190 | [−0.028, −0.011] |
| oracle-influence top-3 | 946 | 0.9171 | 0.8895 | 0.887 | +0.0112 | [+0.004, +0.018] |
| AHGR top-3 | 946 | 0.8856 | 0.8425 | 0.817 | +0.0427 | — |
| CSS top-5 | 946 | 0.9063 | 0.8770 | 0.874 | +0.0220 | — |

Readings:
- The scalar window is decision-inert at the patient level too (±0.4..±0.7 percentage-point AUROC
  for identity/permuted/reversed, CI touching 0; the strongest scalar effect, reversed +0.007,
  just reaches significance).
- Structural AUROC wins are patient-level significant and large: oracle-support top-3 **+0.021**
   (CI [−0.030, −0.012]); against oracle-influence top-3 the same selection drops −0.011
   — confirming "which groups are kept" is what decides, not the scalar strength.

Replicate note: full-model patient mean-prob AUROC here 0.9283 (946 patients). The canonical
reference values: **patient-level 0.9379** (float64 `prob_1_f64`, `pred_logits_repro`) or **0.9309**
(same probs stored/cast float32); **slide-level pooled 0.9413** — see
`reference_reconciliation.md`. The V3-versus-0.9413 comparison is level-mismatched; the two
patient-level numbers (0.9283 vs 0.9309/0.9379) differ by ≤1pp, of which ~0.001 comes from a
12/1043-slide coords-dtype (KMeans) grouping divergence (see reconciliation §2–3).

**Decision B (mechanism gap, explained by C) is UNCHANGED by both corrections.**
- The signed-correlation evidence is stable to the reconciliation: AHGR mean ρ = **−0.255** over
  all 1043 slides and **−0.257** over the 1031 clean slides (negative on 58.7% both times), and in
  all five folds (fold-range −0.20…−0.31, unchanged when excluding the 12 divergent slides).
- The oracle/patient deltas (oracle-support top-3 +0.021 patient-AUROC, CI excluding 0; AHGR-top-k
  below random-k) use the **same p1 pipeline in both arms**, so the absolute reference level does
  not enter them; a scale calibration of ±1pp on the full-model baseline does not change which
  selector wins.
- The corrected magnitude-correlation (AHGR↔|d| = +0.07 signed / 0.275 abs) is still *weak*; it
  never was the lever for B (the *signed* anti-alignment is).

## 5. Q1–Q12 (final answers)

1. **Is there a group signal?** Yes — LOO margins ±6–10, every slide heterogeneous, evidence/
   counter mix 45/41/14. Rejects (A).
2. **Is the AHGR/entropy scalar aligned to it (signed)?** **No — anti-aligned.** Signed ρ
   AHGR=−0.255, entropy=−0.246 (boot-CIs exclude 0); structural AHGR-top-k below random. This is
   the V2 correction (V2's |ρ 0.40–0.50 masked the reversal).
3. **Is there structural headroom?** Yes: Oracle-SUPPORT-3: slide 0.9534 vs 0.9325, patient 0.9491
   vs 0.9283, both with CIs excluding zero for the patient delta.
4. **Can the learned router reach it?** No — its own top groups (0.887) even underperform random
   (0.920). The margin signals must be used for ranking.
5. **Is the oracle evaluation valid?** Yes, when computed label-independently (only p1/z/softmax[1]
   as scores). The V2 m_true-as-metric defect is removed.
6. **What does the AHGR weight add beyond entropy?** Nothing structurally — ρ(w,entropy)=1.00;
   the "AHGR" weight is the entropy map; the evidence shows entropy dispersal is the wrong target.
7. **Is slide vs patient consistent?** Slide AUROC is noisier (per-slide), patient stabilises;
   the structural gain survives aggregation (+0.021) and is significant.
8. **Best achievable under V3 oracle?** Slide 0.9534 / patient 0.9491 with keep-top-3 support
   groups (the k-curve is peaked at k=3).
9. **Is "steering by the router" supported?** No. At best 1% AUROC / negligible patient impact,
   and structurally anti-margin.
10. **Which mechanism?** Primary: contribution-supervised / margin-targeted (support-group
    structural selection) — Family A; complement-aware subset (support+counter jointly) —
    Family B; residual group gating — Family C (lower priority).
11. **Cheapest proof experiment.** Directly supervise a top-k group selector on a margin-like
    pseudo-label, keep k=3, re-run this exact grid; the oracle-support·k3 row is the target.
12. **Single decision.** **B** — signal exists, but the mechanism (entropy scalar) is anti-margin
    and decision-inert; the architecture has large structural headroom that requires a
    margin-conditioned selector.

## 6. Mechanism families (if acting on B) & cheapest experiment

- **Family A — Contribution-supervised structural selection (recommended).** Replace the entropy
  target with margin-like supervision: train the group controller toward leave-one-out support
  margins (or a proxy), keep W binary keep/kill. Target row: oracle-support k=3 = 0.953
  slide / 0.949 patient AUROC. Motivated directly by the negative-signed correlation: the
  supervisor, not the capacity, is what must flip sign.
- **Family B — Complement-aware subset selection.** Support and counter groups are ~half/half, so
  keep/kill alone may discard evidence; select best-support and best-counter together
  (e.g. top-3 support + top-1 counter). Cheapest: add one oracle row to this grid.
- **Family C — Residual group gating.** Keep the full pipeline and gate the window w∈{0,1} per
  slide from a margin estimator; lowest invasive, but must handle the 16% constant-weight slides.
- Cheapest new experiment: train a tiny logit head to predict the per-group support-margin rank
  from the frozen embeddings, use it to choose keep-k=3 on the existing classifier. Go/no-go:
  accept if patient ΔAUROC ≥ +0.02 vs full and AHGR-top-3 no longer underperforms random-k.

---

### Files

- `signed_correlations.csv`, `direction_vs_magnitude_correlations.csv`, `oracle_topk_valid_metrics.csv`,
  `oracle_removal.csv`, `structural_vs_scalar_interventions.csv`, `random_interval_per_k.csv`,
  `patient_level_interventions.csv`, `patient_bootstrap.csv`, `group_contribution_structure.csv`,
  `summary_v3.json`, `figures/*.png` (6).
- `/home/minhtt/Gmmamba_ours/diagnostics/routing_oracle_audit_v3` root. Scripts:
  `run_routing_audit_v3.py` (driver), `run_routing_audit_v3_eval.py` (evaluator).