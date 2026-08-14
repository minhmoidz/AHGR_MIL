# CURRENT_RESEARCH_STATE.md — Live Findings Summary

> What do the **valid** numbers say, and what is the story. Authoritative subset for paper claims
> lives in `results/canonical/**` + the routing-audit v3 doc + the oracle section below.

---

## 1. What we believe (evidenced)

### A. Main method: HIER ≥ IER ≥ baseline
- **TCGA-Lung patient-level AUC (folds 0–4, seed 42, UNI2-h 1536, gate-15 joint):**
  - HIER: `0.9347 ± 0.0364` (mean over folds; values 0.9203/0.9546/0.9714/0.8770/0.9501)
  - IER : `0.9429 ± 0.0245` (values 0.9599/0.9373/0.9737/0.9046/0.9393)
  - HIER-IDENTITY control: `0.9382/0.9406/0.9726` (folds 0–2)
- **Interpretation (patient-level this corpus):** IER ≥ HIER ≥ identity-control at fold-level is
  **not** a monotone demonstration; the ablation-family table is required before claiming
  "HIER beats baseline". **Do not claim any headline without the patient-level recompute + CIs.**
- ESCA supports HIER well (fold0 1.0; others 0.9286/0.9454/0.9017/0.9386).

## 2. Routing-aux study (v3 — the correction)

**Findings (from `diagnostics/routing_oracle_audit_v3/ROUTING_ORACLE_AUDIT_V3.md` + `summary_v3.json`):**
- **Signed aux→AUC correlation** (pooled, 1043 slides, canonical split):
  AHGR `−0.255` (boot95 `[−0.288, −0.225]`, 69.6% neg), group-entropy `−0.246` (boot95
  `[−0.278, −0.221]`, 68.5% neg), CSS `−0.105` (boot95 `[−0.131, −0.079]`); all CIs exclude 0 →
  **higher router/aux sharpness → lower achieved AUC**: the useful signal of value is
  **uncertainty** (group-entropy), not hard margins.
- **Oracle-routing horizon** (meaning: optimal deterministic router, the upper bound):
  full-model patient-AUC `0.9325`; oracle top-1 `0.7928`; component top-3 `0.8871` vs random top-3
  admit `0.9204` → naive top-k AHGR ordering is **worse than random-order** selection; but
  oracle-taken-support (top-3 shown into model) reaches **0.9534** vs 0.9325 → headroom exists but
  requires a **learned** router, not the current AHGR argmax.
- **Decision-B/C** (routing-oracle vs AUX mask) explored in `ROUTING_ORACLE_AUDIT_V3.md`; this is
  the **only** routing document to quote (v2 interim, v1 invalidated).

> Note the v3 vs v1 difference: v1 had a metrics bug making scalar-criterion look strong; nothing
> in v3 quotes v1 sink. **v1 is invalidated.**

## 3. Status of the canonical / fair suite

- HIER+IER full canonical: ✅ complete;
- HIER-IDENTITY fold0–2 ✅ (fold3 = checkpoint exists but no metrics/predictions — incomplete;
  fold4 missing; see EXPERIMENT_REGISTRY §A3);
- ESCA HIER ✅ complete;
- external baselines under fair protocol (`scripts/run_fair_all.sh`): **NOT yet run** —
  `results/sota_canonical` are only 30-epoch fold-0 screens.
- → Next experiment (highest value) = **run the 6 fair baselines on the canonical split** so that
  a real model-vs-baseline table becomes evidence (see `PROPOSED_TIER2_CHANGES.md`).

## 4. Ablation roadmap / parked

- oracle / routing v3 → all numbers as reviewed-commit.
- temperature/calibration → `diagnostics/calibration*` tools; continue after fair-base.
- SWA, warm-restart, uniform-ctrl ablations → parked (provenance present).

## 5. Warnings (always on)

1. **Never mix 647-slide and canonical splits.**
2. Quote **patient-level** numbers (label every slide-level as such).
3. Don't cite `ROUTING_ORACLE_AUDIT.md` (v1, invalidated); cite v3.
4. `results/sota_canonical/**` is a screen, not a baseline table.
5. Any new result folder must go under `results/canonical/TCGA-<D>/{model}` with
   `provenance.yaml`+`config.yaml`+`metrics.json`+`predictions.csv`, else **not** a claim.