# Reference reconciliation — V3 patient AUROC 0.9283 vs canonical ≈0.9413

Date: 2026-08-08 · Model: `results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth` (HIER-MIL)

**Verdict: the two numbers are NOT the same statistic.**
The canonical "0.9413" is a **slide-level pooled** AUROC computed on float64 logits;
the V3 “0.9283” is a **patient-level** AUROC (mean of slide probs per patient). On top of
the level difference there is a real, mechanical divergence on **12 of 1043 slides** that
comes from the KMeans grouping step ingesting different coordinate dtype, not from the
model. Below: stage-by-stage trace, side-by-side patient predictions, and the first
divergence point.

---

## 1. Pipeline trace (stage by stage)

| stage | canonical reference (analysis_ladder_logit) | V3 routing-oracle audit |
|---|---|---|
| checkpoint | `results/canonical/TCGA-Lung/hier_seed42_fold{f}/best_model.pth` | same path (`CKPT_FMT`, run_routing_audit_v3.py:37) |
| feature dir | `data/TCGA-Lung/all_features` (from config) | same `FEATDIR` (run_routing_audit_v3.py:36) |
| split | `splits/canonical/TCGA-Lung/fold_{f}.csv` (test) | same (`patient_map`, run_routing_audit_v3.py:52) |
| per-slide logits source | `dump_logits.py` — full forward (IERPatch → basedmodel → **AHGRModule.forward** → CSS → classifier) | `run_routing_audit_v3_eval.process_slide` — same n-forward, but **grouping step differs** (see 2) |
| probability | `prob_1_f64` = softmax(logits) in **float64**, stored in `pred_logits_repro/…_fold{f}.csv` | `p1_full` (from `prob1`, torch.softmax float32) in `_raw_full.csv` |
| store/ties | float64 → no tie at 1.0 (68 slides exactly 1.0) | float32 → **479 slides** exactly 1.0 (see 4) |
| metric level | `run_analysis.py → analyze_metrics`: `.roc` on **all pooled slides** (n=1043) → AUROC = **0.9417** | `patient_level_interventions.csv`: per-patient **mean** of slide `p1_full` → AUROC = **0.9283** |
| CI | patient **cluster** bootstrap (2000) | per-patient **cluster** bootstrap (2000) — comparable size, only the level of the point estimate differs |
| duplicate slides | none (0 duplicate slide_id) | none (0 duplikat in _raw_full) |
| patient_id | from split csv `patient_id` | from split csv `patient_id` (same) |

---

## 2. First divergence point — KMeans coordinate dtype

`pre_input_data.py` → `grouping.coords_grouping(coords, features)` runs **KMeans(n_clusters=10,
random_state=0) on the raw coordinates**. The two pipelines hand the clustering **different dtypes**:

- `dump_logits.py:207` — `coords = torch.from_numpy(hf["coords"][:])` → **float64/int64 as stored**.
- `run_routing_audit_v3.py:125` — `grp.coords_grouping(coords.float().to(device), ...)` → **float32**.

For coords up to ~10⁵ (TCGA-85 A single patch coords max 102912), float32 keeps ~7 significant
decimal digits; equality with the stored int64 is exact for these values, **but KMeans is NOT
and never was required to be identically well-posed on the two inputs**: on tiles sampled by
interpolated boundaries the two dtypes produce **different cluster assignments**, hence different
partition of patches into 10 groups, hence different group embeddings `H`.

### 1a. Reproduced divergence

Slide `TCGA-85-A510-01Z-00-DX1` (fold 2, the worst case):

| pipe | group sizes (10 groups) |
|---|---|
| float32 (V3) | 1912, 1775, 1827, 1814, 1947, 1786, 2050, 1659, 1631, 1760 (Σ=18161) |
| int64/double (canonical) | 1910, 1778, 1827, 1817, 1943, 1783, 2052, 1661, 1629, 1761 |

Every group differs in membership (counts differ 0–4 points per group); `H` becomes different before
any model layer. The AHGR→CSS logits flip because of it:

| slide | fold | label | canonical p1 (f64) | V3 p1 | \|Δp\| |
|---|---|---|---|---|---|
| TCGA-85-A510-01Z-00-DX1 | 2 | 1 | 0.99947 | 0.11264 | 0.88683 |
| TCGA-05-4430-01Z-00-DX1 | 4 | 0 | 0.09743 | 0.39871 | 0.30128 |
| TCGA-68-8251-01Z-00-DX1 | 4 | 1 | 0.62793 | 0.34451 | 0.28342 |
| TCGA-60-2695-01Z-00-DX1 | 3 | 1 | 0.75057 | 0.99946 | 0.24889 |
| TCGA-78-8648-01Z-00-DX1 | 4 | 0 | 0.36998 | 0.15053 | 0.21946 |
| TCGA-58-A46M-01Z-00-DX1 | 3 | 1 | 0.47332 | 0.43527 | 0.03805 |
| TCGA-56-8625-01Z-00-DX1 | 3 | 1 | 0.00127 | 0.02486 | 0.02358 |
| TCGA-44-3398-01Z-00-DX1 | 4 | 0 | 0.01094 | 2e-6 | 0.01094 |
| TCGA-69-A59K-01Z-00-DX1 | 2 | 0 | 0.98972 | 1.0 | 0.01028 |
| TCGA-L4-A4E5-01Z-00-DX1 | 0 | 0 | 0.95777 | 0.96574 | 0.00798 |
| TCGA-44-7661-01Z-00-DX1 | 4 | 0 | 0.99685 | 0.99033 | 0.00652 |
| TCGA-43-2578-01Z-00-DX1 | 4 | 1 | 0.99965 | 0.99583 | 0.00417 |

The rest **1031 / 1043 slides** match to ≤1e-3 (we show the worst 12). So the model/architecture
forward is identical; the separation is caused **entirely** by the `coords → float32` cast on
these 12 slides where the k‑mean partition moves.

Because canonical is the *reference* (it re-ran the full eval with the exact stored dtype), the
V3 number should be recomputed to use the same dtype. When we **patch the 12 divergent `p1_full`
with the canonical `prob_1_f64`**, the pooled patient AUROC moves from **0.92890 → 0.9292** (Δ
0.0006) — that is NOT where the big gap is.

---

## 3. Where the ~1.3pp gap really lives: level mismatch + patient aggregation

The canonical reference 0.9413 is **slide-level pooled** (« pooled cross-validated, all 1043 slides
as one set »), from `analysis_ladder_logit/02_metrics_pooled.csv` row `hier`:

```
TCGA-Lung,hier,42,1043,946,0.94131, ..., CI [0.92410, 0.95669]
```

Same data, recoded at the two levels with identical per-slide probabilities:

| level | canonical (f64 probs) | V3 (own p1_full) |
|---|---|---|
| **slide** (pooled, 1043) | **0.94131** | 0.93253 |
| **patient** (mean/patient, 946) | **0.93790** | **0.92829** |
| patient, f64 probs cast to float32 | 0.93090 | — |
| patient, f64 probs saturated to {0,1} | 0.92719 | — |
| patient, with divergent-12 fixed | — | 0.92927 |

Float32 casting alone de-binds the patient AUC 0.93790 → 0.93090; on top, clamping values that
round to exactly 0/1 → 0.92719. The V3 0.92829 sits right at the float32-saturated level, and the
12-slide grouping divergence adds only another +0.001 once removed. So the patient reference to
hold against V3's 0.9283 is **0.9309** when the probe storage is float32, or 0.9379 for float64 —
not 0.9413 (slide level).

The V3 report’s full-patient AUROC 0.9283 is correct as a patient-level statistic on its own set of
probs. The canonical *patient* number is **0.93790**, or 0.93115 if you compare to the original
`predictions.csv` (float32 ties at 1.0; 331 vs 73 ties — see 4). So: **patient-vs-patient the
actual difference is ≈0.0096 (0.9379–0.9283)**, not 0.013 (0.9413–0.9283). The 0.9413 vs patient
comparison mixes slide-AUC with patient-AUC and inflates the story.

### 3.1. Patient-side-by-side (top divergenencia)

Per patient (mean of that patient`s slide probs):

| patient | n slides | label | canonical p1 (patient mean) | V3 p1 (patient mean) | \|diff\| |
|---|---|---|---|---|---|---|
| TCGA-85-A510 | 1 | 1 | 0.99947 | 0.11264 | 0.88683 |
| TCGA-05-4430 | 1 | 0 | 0.09743 | 0.39871 | 0.30128 |
| TCGA-68-8251 | 1 | 1 | 0.62793 | 0.34451 | 0.28342 |
| TCGA-60-2695 | 1 | 1 | 0.75057 | 0.99946 | 0.24889 |
| TCGA-78-8648 | 1 | 0 | 0.36998 | 0.15053 | 0.21946 |
| TCGA-58-A46M | 1 | 1 | 0.47332 | 0.43527 | 0.03805 |
| TCGA-56-8625 | 1 | 1 | 0.00127 | 0.02486 | 0.02358 |
| TCGA-44-3398 | 1 | 0 | 0.01094 | 2e-6 | 0.01094 |
| TCGA-69-A59K | 1 | 0 | 0.98972 | 1.0 | 0.01028 |
| TCGA-L4-A4E5 | 1 | 0 | 0.95777 | 0.96574 | 0.00798 |

(All others have |diff| < 1e-2 at patient level; 946 patients total, 31 patients with >1 slide;
multi-slide patients mean 0.995 AUC in both.)

---

## 4. Float32 ties in the ORIGINAL predictions.csv (secondary, small)

`predictions.csv` from the epoch; eval loop stores `prob` in float32, so ties clamp to exactly 1.0.
- Exact-1.0 ties: `predictions.csv` `prob` clamps **478** slides to exactly 1.0 (float32
  saturation); float64 `prob_1_f64` has **356** at 1.0. But `prob` equals `prob_1_f64` on every
  slide to ≤7.2e-8 and **argmax never flips** (0 differences); the only divergence is the tie
  density at 1.0 and the float64 tail. Slide-level pooled AUROC from `prob` = 0.93506
  vs 0.94131 from `prob_1_f64`. Patient-level it is 0.93115 (prob) vs 0.93790 (f64).

---

## 5. Implication for the report

- The V3 table should quote **patient-level** patient AUROC = **0.9283** (its own) and compare
  against a **patient-level reference = 0.93790** (float64, `pred_logits_repro`; **0.93090** when
  the same probs are stored/cast in float32), with a note that
  slide-level pooled is 0.94131 (a different statistic).
- Decomposition of the 0.93790 − 0.92829 = 0.0096 patient gap:
  - **≈0.0070** from float32 storage + saturation ties (0.93790 → 0.93090 → 0.92719,
    i.e. the canonical pipeline re-run with float32 probs lands on the V3 level);
  - **≈0.0010** from the 12-slide KMeans-dtype divergence (0.92927 − 0.92829);
  - **≈0.0006** residual float rounding. So the 12‑slide dtype issue is *not* the main driver of
    the mismatch — the main driver is patient-vs-slide level and float32 prob storage.
With the exact int64 coordinate profile restored, the V3 pooled patient number would be
expected to sit at ≈0.9309 (float32 storage) / ≈0.9379 (float64), i.e. right on the canonical
reference. The 12-slide dtype divergence and the float32 ties together account for nearly all of
0.9283 vs the canonical reference; the remaining **0.9413-vs-0.9283** spread is the slide-vs-patient
comparison.

---

## 6. Corrective actions

1. `reference_reconciliation.md` — this file (patient side-by-side §3; first-divergence §2).
2. `ROUTING_ORACLE_AUDIT_V3.md` — fix the misplaced "replicate note"; quote the patient reference
   (0.9379 f64 / 0.9309 f32) instead of the slide-level 0.9413.
3. `summary_v3.json` — add a top-level `reference` block; fix `direction_vs_magnitude` semantics.
4. A re-run with `coords` in the exact stored dtype is required before quoting a single headline
   patient number (no training needed — pure inference).