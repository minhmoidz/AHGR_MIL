# HIER-MIL Execution Roadmap to TMI Publication

**Companion to:** `docs/HIER_MIL_PROJECT_PLAN.md` (status tracker / source of truth).
**This file:** the *forward execution path* — strict quantitative gates per phase + risk/contingency decision trees.
**Target venue:** IEEE TMI (Q1). Standards calibrated for the strictest reviewer.
**Compute regime:** abundant (multi-GPU). Full protocol: multi-seed × multi-fold × multi-dataset × all SOTA baselines.
**Created:** 2026-05-31 | Owner: research engineer (server) + PM agent.

---

## 0. How to Use This Roadmap

1. **Phases are sequential and gated.** Do not start phase N+1 until phase N's **HARD GATE** is met *with committed evidence* (log file path in `docs/logs/`).
2. **A gate is a quantitative PASS/FAIL test, not an opinion.** If a metric misses the threshold → go to that phase's **CONTINGENCY** branch, do not "round up" and proceed.
3. **Every gate has a contingency.** Bad results are not failure — they are a routing signal. The contingency tells you *what to re-run or how to pivot* so you do not waste a publication cycle.
4. **Honesty rule (inherited from plan §0).** No self-certification. Tick `[x]` only with command + output + date + agent.
5. **Kill-switches (§K).** Three global conditions where you STOP the headline narrative and switch to a fallback narrative (§F). Check them at every gate.
6. **The single most important early test is P3 (statistical validation).** It decides whether the "two-level routing" story is real *before* you spend compute on 4 datasets. Treat it as the project's go/no-go.

---

## 1. Master Phase Tracker

| Phase | Name | Purpose | Gate (one-line) | Status |
|-------|------|---------|-----------------|--------|
| P1 | Baseline reproduction (5-fold NSCLC) | Sanity + first signal | DONE (see plan §6) | ✅ |
| **P2** | **Core ablation + config freeze** | Pick the ONE config; isolate IER vs AHGR | Best config chosen; component effects explained | 🟢 next |
| **P3** | **Statistical validation (KILL-SWITCH)** | Is HIER>IER>baseline *significant*? | paired bootstrap p<0.05 HIER vs baseline on NSCLC | ⬜ |
| **P4** | **SOTA baseline reproduction** | Same-feature, same-split competitors | ≥6 baselines reproduced within ±2% of published | ⬜ |
| **P5** | **Multi-dataset benchmark** | Generalization across tasks | Win/calibration-win on ≥2 of 4 datasets | ⬜ |
| **P6** | **Full statistics + multi-seed** | Paper-grade numbers | 3 seeds×5 folds, 95% CI, DeLong matrix | ⬜ |
| **P7** | **Interpretability + efficiency** | The "why it works" + cost story | entropy maps coherent; params/FLOPs reported | ⬜ |
| **P8** | **Paper package** | Manuscript-ready | all tables/figures frozen, repro checklist | ⬜ |

> **Optional / conditional:** SoftTopK-CSS (old plan P3) is **OFF the critical path**. Only attempt it if P2 shows the CSS max-pool bias is a measurable problem AND you have a stable HIER. Adding architecture while AHGR is already unstable increases risk. Treat as a *second paper* candidate, not a dependency.

---

## 2. Global Quality Standards (apply to EVERY run, every phase)

These are non-negotiable for TMI. A run that violates any of these is **invalid** regardless of its metrics.

- [ ] **Patient-level disjoint splits** verified by `datasets/manifest.py` (evidence: `docs/logs/*_manifest_leakage_check.txt`). Re-run for every new dataset.
- [ ] **Test set never used for model selection.** Selection on `val` only. (Code already correct: `run_ours.py` selects on `val_auc`.)
- [ ] **Fixed seed recorded** in `config.yaml`. For headline tables, ≥3 seeds.
- [ ] **Determinism documented.** `cudnn.benchmark=True` makes runs non-bit-reproducible → for headline numbers set `deterministic=True, benchmark=False` and re-confirm, OR report mean±std over seeds (preferred). State which in the paper.
- [ ] **Same features (UNI2-h 1536), same splits, same grouping seed** across ALL methods being compared. This is the #1 thing reviewers attack — any mismatch invalidates the comparison.
- [ ] **No NaN/Inf** in any loss component at any epoch (grep the log).
- [ ] **Metrics computed by ONE shared evaluator** (`evaluate_runs.py::evaluate_predictions_df`) from `predictions.csv` — never hand-copied from stdout.
- [ ] **KMeans grouping consistency:** unify val and final-test grouping (currently val may use `.pkl` cache while final test re-groups fresh — see plan W3). Fix before freezing headline numbers.

---

## 3. Phase Details, Gates & Contingencies

### P2 — Core Ablation & Config Freeze

**Objective:** Decide the single HIER-MIL configuration to carry forward, and quantify what IER and AHGR each contribute. The ablation script already exists (`docs/HIER_MIL_IMPLEMENTATION_PLAN.md` → `run_p2_ablations.sh`, fold-0 TCGA-Lung).

**Runs (fold-0 first, cheap):**
- Component grid is already in P1: {baseline, +IER, +AHGR, +HIER}. Reuse those 5-fold numbers.
- Hyperparameter ablations (Abl-1..5): entropy_mode (linear/parabola), warmup (0/5), γ (0.001/0.01/0.05), clamp ([0.5,2]/[0.2,3]), τ (2/4).
- **Add two missing ablations critical for the paper's defense:**
  - **Abl-6 (entropy-head necessity):** replace `MultiClassEntropyHead` routing with *random* routing weights (same clamp). If random ≈ entropy → the entropy signal is NOT what helps. **This is the reviewer's #1 attack; pre-empt it.**
  - **Abl-7 (attention-only):** IER with α=0 (entropy injection off, attention MLP only). Separates "attention reweighting" gain from "entropy" gain.

**HARD GATE (all must hold):**
1. Best config identified by **val** AUROC on fold-0, then **confirmed on full 5-fold** (do not freeze a config on fold-0 alone).
2. No run produces NaN.
3. **Abl-6 decisive:** entropy routing beats random routing by a non-trivial margin on fold-0 val (else the entropy mechanism is not justified → see contingency).
4. Component story is explainable in one sentence backed by numbers.

**Evidence:** `docs/logs/P2_ablation_*.txt`, ablation table filled in plan §7 + Phase-2 doc.

> **CONTINGENCY — decision tree:**
> - **AHGR keeps hurting (already observed: 93.98<94.65, ±3.11).**
>   → (a) Diagnose: is it the CSS max-pool interaction? Log group-weight vs CSS-selection rate. (b) Try AHGR with smaller α/β and τ=2. (c) If still hurts in 5-fold after tuning → **demote AHGR**: HIER-MIL becomes "IER (primary) + AHGR (ablation-only, shown insufficient alone)". The two-level claim weakens — escalate to P3 kill-switch logic early.
> - **Abl-6: random ≈ entropy.** → The contribution is "learned reweighting", not "entropy". Two options: (a) reframe contribution honestly as adaptive reweighting; (b) strengthen the entropy signal (detach ablation, temperature sweep, parabola). Do NOT claim "entropy-guided" if random matches it — reviewers will run this exact test.
> - **Parabola ≫ linear.** → switch default to parabola, document in decision log.
> - **All configs within noise of each other.** → routing effect is marginal; the method may not be the headline. Pre-position the fallback narrative (§F) now, not at P8.

---

### P3 — Statistical Validation  ⚠️ **PROJECT KILL-SWITCH**

**Objective:** Before spending compute on 3 more datasets, prove the central claim is *statistically real* on NSCLC. This is the cheapest place to discover the paper does/doesn't have legs.

**Procedure (on the frozen P2 config, 5-fold NSCLC predictions):**
- **Paired bootstrap** (n=2000 resamples of the pooled test predictions) for ΔAUROC of: HIER−baseline, HIER−IER, IER−baseline. Report mean Δ + 95% CI + p.
- **DeLong test** for AUROC pairwise (per fold + pooled).
- Same for AUPRC (bootstrap) and ECE (bootstrap, lower=better).
- Build `tests/stat_compare.py` (binary + multiclass aware) — reusable in P6.

**HARD GATE — interpret with this table:**

| Result | Verdict | Action |
|--------|---------|--------|
| HIER > baseline, p<0.05 **AND** HIER > IER, p<0.05 | ✅ STRONG: two-level routing justified | Proceed to P4 with confidence |
| HIER > baseline, p<0.05 **BUT** HIER ≈ IER (n.s.) | 🟡 PARTIAL: IER is the contribution, AHGR redundant | Reframe as single-level IER paper; keep AHGR as ablation. Proceed to P4. |
| HIER ≈ baseline (n.s.) on AUROC **BUT** ECE/robustness sig. better | 🟠 PIVOT: go to fallback §F (calibration/robustness primary) | Proceed to P4 measuring the fallback axis as primary |
| HIER ≈ baseline on everything | 🔴 KILL: no signal | STOP. Do not run P4–P8 yet. Re-design (§K.1). |

> **CONTINGENCY:** The 🟡 branch is the *most likely* given current data (HIER 96.12 vs IER 95.52, overlapping ±). **Pre-accept this**: a clean, significant single-level **IER** result that beats SOTA + improves calibration is a publishable TMI paper. Do not force the two-level story if statistics don't support it — a forced claim gets desk-rejected. Decide A/B framing here and tell the writing to match.

---

### P4 — SOTA Baseline Reproduction  (NEW — plan is missing this; mandatory for TMI)

**Objective:** Reproduce competitors on **identical UNI2-h features + identical patient-disjoint splits + identical grouping**. Without this, TMI rejects on "unfair comparison".

**Required baselines (you confirmed all runnable):**
- [ ] ABMIL (gated attention)
- [ ] CLAM-SB / CLAM-MB
- [ ] TransMIL
- [ ] DTFD-MIL
- [ ] DSMIL
- [ ] MambaMIL
- [ ] GMMamba (original, no routing) — this is the true ablation baseline, distinct from our "baseline" (GMMamba pipeline w/o IER/AHGR)

**HARD GATE:**
1. Each baseline's NSCLC AUROC is within **±2% absolute** of its published value (sanity that reproduction is correct). If wildly off → your feature/split differs or the impl is wrong; fix before comparing.
2. All baselines use the *same* `predictions.csv` → `evaluate_runs.py` pipeline (no metric inconsistency).
3. Comparison table (mean±std 5-fold) committed.

> **CONTINGENCY:**
> - **A baseline can't reproduce (>2% off).** → Don't silently report a weak number (reviewers know the published value). Either fix, or cite the published number AND your reproduction with a footnote. Never inflate your win by under-tuning a competitor.
> - **A SOTA baseline beats HIER/IER on AUROC.** → This is the real test. If our method still wins on calibration/robustness/efficiency → that becomes the headline (§F). If it loses on everything → §K.2.
> - **HIER/IER beats all SOTA significantly.** → Strong paper. Lock narrative A.

---

### P5 — Multi-Dataset Benchmark

**Objective:** Show the effect generalizes, not a NSCLC artifact. TMI expects ≥3-4 datasets.

**Datasets (priority order):**
- [x] TCGA-NSCLC (binary) — done
- [ ] TCGA-RCC (3-class) — **first multiclass test of the C2 fix; run a 1-epoch smoke first to confirm no crash in predictions/metrics block.**
- [ ] TCGA-ESCA (binary, small — also tests the wide/long split-CSV converter, plan W4)
- [ ] CAMELYON16 (binary, different tissue/scanner — tests cross-domain)
- [ ] (TMI-plus) CAMELYON+ 4-class or BRACS — external/harder

For each dataset, for each method (HIER + chosen baselines): 5-fold, same evaluator, `manifest.py` leakage check FIRST.

**HARD GATE:**
1. `manifest.py` clean on every new dataset (committed log) **before** any training.
2. RCC multiclass runs end-to-end (smoke) before full runs.
3. Method wins (AUROC or the §F fallback axis, per P3 verdict) on **≥2 of 4** datasets with consistent *direction*.

> **CONTINGENCY:**
> - **Wins on NSCLC only, flat/loses elsewhere.** → honest dataset-specific framing is weak for TMI. Investigate: is it cancer-type, scanner, or class-count dependent? A *characterization* of when entropy routing helps can itself be a contribution. Else → MICCAI-scope / §F.
> - **RCC (3-class) regresses badly.** → multiclass entropy head may need per-class temperature; check entropy distribution by class. Report honestly; binary may be the method's sweet spot.
> - **CAMELYON16 (small tumour regions) wins big.** → strong story: entropy routing helps most when signal is sparse (ITC/micro-mets). Lead with this — it's mechanistically compelling.

---

### P6 — Full Statistics & Multi-Seed

**Objective:** Paper-grade numbers with uncertainty.

- [ ] **3 seeds × 5 folds** for HIER (+ chosen variant) and top-3 baselines, on the headline datasets.
- [ ] 95% bootstrap CI on every reported metric.
- [ ] **DeLong/paired-bootstrap matrix** (method × method) per dataset.
- [ ] Calibration suite: ECE, Brier, reliability diagrams (binned).
- [ ] Cross-seed AND cross-fold std reported separately (don't conflate).

**HARD GATE:** Every headline claim in the abstract has a CI and a p-value behind it. No claim survives without statistical support.

> **CONTINGENCY:** If multi-seed variance *swamps* the method gap (i.e., seed std > method Δ) → the effect is fragile. Report it honestly as "improves on average; sensitive to initialization" and lean on robustness/calibration. This is exactly why we do multi-seed *before* writing, not after.

---

### P7 — Interpretability & Efficiency

**Objective:** The "why it works" (mechanism evidence) + the cost story (Mamba efficiency). You selected interpretability AND efficiency as fallback axes — build them as first-class even in narrative A.

- [ ] Patch entropy heatmap on WSI thumbnail (correct vs incorrect slides).
- [ ] Routing-weight heatmap; verify high weight ↔ diagnostically relevant regions (ideally vs pathologist annotation on CAMELYON16).
- [ ] **Mechanism check (ties back to Abl-6):** show entropy actually diversifies over training (plot `[HIER-stats]` pH/gH mean±std vs epoch). If pH stays ≈0.99 flat → entropy isn't learning → interpretability claim is hollow. **Verify this from the full-training logs (plan W5).**
- [ ] Efficiency table: #params, FLOPs/forward, peak GPU mem, throughput (slides/s) vs TransMIL/DTFD/etc. Mamba's linear scaling is a genuine selling point.

**HARD GATE:** Interpretability figures are *coherent and reproducible*, not cherry-picked. Efficiency numbers measured on identical hardware.

> **CONTINGENCY:** If routing weights don't correlate with annotated tumour regions on CAMELYON16 → drop the "localization" claim; keep entropy-diversity-over-training as the mechanism evidence. Never over-claim interpretability — it's the easiest figure for reviewers to distrust.

---

### P8 — Paper Package

- [ ] Main results table (P4/P5) + statistics (P6).
- [ ] Ablation table (P2) incl. Abl-6 (random routing) and Abl-7 (attention-only).
- [ ] Calibration + reliability figures (P6/P7).
- [ ] Interpretability + efficiency figures (P7).
- [ ] Dataset statistics + leakage-check statement (P-global).
- [ ] Limitations section (honest: where it doesn't help — AHGR instability, dataset dependence).
- [ ] Reproducibility checklist (seeds, folds, feature extractor, grouping seed, determinism setting).
- [ ] Code release (strip `/home/minhtt/...` server paths; add README + env file).

**HARD GATE:** Every number in the paper traces to a committed `predictions.csv` + evaluator run. A reader could regenerate every table from the repo.

---

## K. Global Kill-Switches (check at every gate)

- **K.1 — No statistical signal anywhere (P3 🔴):** HIER ≈ baseline on AUROC, AUPRC, ECE, robustness — all n.s. → STOP. Re-design: (a) the entropy head may be dead (verify pH diversifies — plan W5); (b) routing clamp too tight (try wider); (c) aux loss γ too small to shape representation. Run a focused diagnostic sprint on fold-0 *before* any multi-dataset spend.
- **K.2 — Loses to SOTA on every axis (P4):** A strong existing method beats us on AUROC, AUPRC, ECE, *and* efficiency → the method is not competitive as-is. Pivot to §F.4 (characterization/negative-result study) or redesign the routing.
- **K.3 — Leakage discovered late:** if any `manifest.py` ever returns leakage on a dataset already trained → all that dataset's numbers are void. Re-split (patient-disjoint), re-run. Never publish a leaked number.

---

## F. Fallback Narrative Ladder (you enabled ALL four axes)

Pick the highest rung the evidence supports. Decide the rung at **P3**, refine at **P5**, lock at **P6**.

- **Plan A — "Two-level entropy routing beats SOTA" (best).** Requires P3-STRONG (HIER>IER>baseline sig.) + P4 win + P5 ≥2 datasets. Full method as designed.
- **Plan B — "Entropy-guided patch routing (IER) for Mamba-MIL".** Requires P3-PARTIAL (IER sig. > baseline; HIER≈IER). Single-level, cleaner story, AHGR shown as ablation. *Most likely given current data — fully publishable.*
- **Plan C — "Better-calibrated, more robust Mamba-MIL".** AUROC ≈ SOTA but ECE/Brier sig. better + lower cross-seed/fold variance + efficiency. Calibration is under-served in MIL → genuine TMI angle. Uses your calibration+robustness+efficiency axes.
- **Plan D — "When does entropy routing help? A characterization study".** If wins are dataset/sparsity-dependent. Turn the inconsistency into the contribution: characterize *conditions* (sparse-signal slides, ITC/micro-mets) under which entropy routing helps. Strong if paired with CAMELYON16 sparse-region analysis.

> **Rule:** never write Plan A's claims on Plan B's evidence. The roadmap's whole point is that you *know which plan you're on by P3* — months before writing — so you can re-research in time if needed.

---

## Immediate Next Actions (carry to server)

1. **P2:** add Abl-6 (random routing) + Abl-7 (attention-only α=0) to `run_p2_ablations.sh`; run fold-0; confirm best config on 5-fold. → fill plan §7.
2. **Build `tests/stat_compare.py`** (paired bootstrap + DeLong, binary+multiclass) — needed for P3 and P6.
3. **P3 kill-switch:** run stats on existing P1 5-fold predictions NOW (cheap, no training) to get an *early read* on which Plan (A/B/C) you're on. ← do this even before P2 finishes; it costs nothing and may save weeks.
4. **Before RCC:** 1-epoch smoke to confirm the C2 multiclass fix doesn't crash `predictions.csv`/`metrics.json`.
5. Unify val/test KMeans grouping (plan W3) before any headline number is frozen.

---

*End of HIER_MIL_EXECUTION_ROADMAP.md — gates are PASS/FAIL, not opinions. Append evidence; never loosen a gate to proceed.*
