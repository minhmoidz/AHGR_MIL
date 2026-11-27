# sota_baseline_table.md — CGGR (SOICT 2026)

> Stage 6 artifact. Baseline numbers from verified internal results (canonical
> split, TCGA-Lung/LUAD-vs-LUSC). TODO markers where external SOTA is unverified.

## TCGA-Lung (LUAD vs LUSC), 5-fold, canonical 1043-slide split

| Method | slide AUC (mean±std) | patient AUC (mean±std) | source | status |
|--------|----------------------|------------------------|--------|--------|
| HIER (AHGR entropy router) — OUR baseline | 0.9376 ± 0.0303 | 0.9347 ± 0.0364 | `results/canonical/TCGA-Lung/hier_seed42_fold{0..4}/metrics.json` | ✅ verified (this repo) |
| IER (IERPatch only, no AHGR) | — | 0.9429 ± 0.0245 | `results/canonical/TCGA-Lung/ier_seed42_fold{0..4}/` | ✅ verified (this repo) |
| HIER-IDENTITY control | — | 0.9382/0.9406/0.9726 (f0-2) | `results/canonical/TCGA-Lung/hier_identity_seed42_fold{0,1,2}/` | ✅ verified (this repo, folds 0-2) |

## External baselines (fair protocol) — NOT YET RUN on canonical split

| Method | status |
|--------|--------|
| GMMamba, MambaMIL, TransMIL, ACMIL, DSMIL, IBMIL | ⚠ `results/sota_canonical/` are 30-epoch fold-0 screens only — NOT fair-protocol 5-fold. `TODO_RESULT_NEEDED:` |

> Note: paper ATC 2026 (already accepted) reported GMMamba 96.80±1.15 / AHGR
> 97.05±0.50 on the OBSOLETE 647-slide split — NOT comparable to canonical
> numbers above. Do NOT mix.

## Oracle / mechanism references (routing-audit v3, verified)

| Quantity | Value | source |
|----------|-------|--------|
| AHGR weight vs LOO margin ρ | −0.255 [−0.29,−0.22] (69.6% neg) | `diagnostics/routing_oracle_audit_v3/summary_v3.json` |
| entropy vs LOO margin ρ | −0.246 | same |
| CSS affinity vs LOO margin ρ | −0.105 | same |
| Oracle-support top-3 slide AUROC | 0.9534 vs full 0.9325 | same |
| AHGR-top-3 (k=3) | 0.887 vs random-k 0.920 | same |
