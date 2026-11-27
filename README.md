# Confounding-Aware Benchmark Validation (CABV)
## When Patient-Disjoint Is Not Site-Independent: Support-Aware Evaluation of Pathology Foundation Models (SOICT 2026)

### Overview
This repository contains the official evaluation framework and code for **CABV** (Confounding-Aware Benchmark Validation), a support-aware evaluation protocol for computational pathology foundation models. CABV identifies empirical site--label support deficits, computes pairwise partial identification envelopes of width $2\omega$, constructs non-dominated model sets, and evaluates budgeted active acquisition policies.

### Quick Reproduction
To run the full suite of benchmark audits, simulations, and certificate checks:
```bash
python run_audit.py --all
```

### Paper Artifacts & Results Mapping
| Paper Item | Description | Generating Script / Result Artifact |
| :--- | :--- | :--- |
| **Table 1** | CABV certificates across designs | `soict_siteconfound/manuscript/tables/tab_certificate.tex` |
| **Table 2** | Target sensitivity & domain resolutions | `results/revision_v3/domain_resolution_audit.csv` |
| **Table 3** | Out-of-fold TCGA-Lung model rankings | `soict_siteconfound/manuscript/tables/tab_oof.tex` |
| **Fig. 1** | CABV workflow schematic | `soict_siteconfound/manuscript/figures/fig_cabv_overview.png` |
| **Fig. 2** | Uncertainty descent & contradiction | `soict_siteconfound/make_budgeted_audit_figure.py` |
| **Proofs** | Full mathematical proofs (Prop 1, Cor 1-3, Thm 1) | `soict_siteconfound/PROOFS.md` |
| **Model Cards**| MIL-A (CLAM-SB) and MIL-B (TransMIL) specifications | `soict_siteconfound/revision_v3/MODEL_CARDS.md` |

---

# HIER-MIL — Project Details

## One-line status
- HIER / IER canonical runs (TCGA-Lung, patient-stratified 5-fold, seed 42): both **complete and
  evidenced** (`results/canonical/TCGA-Lung/`). Patient-AUC (mean over folds): HIER
  `0.9347±0.0364`, IER `0.9429±0.0245` — see CURRENT_RESEARCH_STATE.
- Routing-oracle study: **v3 is the authoritative version** (`diagnostics/routing_oracle_audit_v3/`).
- Fair baselines (6 ext. methods on canonical split): **not yet run** — `sota_canonical` is a
  30-epoch fold-0 screen.

## Repo conventions you must follow

1. **Splits**: ONLY `splits/canonical/TCGA-Lung/` for Lung claims; the 647-slide legacy split is
   obsolete/quarantined.
2. **Metrics**: primary = **patient-level** (CI bootstrap over patients). Label slide-level as such
   (`SLIDE_LEVEL`).
3. **Runs** must land under `results/canonical/TCGA-<D>/{model}/` with
   `provenance.yaml`+`config.yaml`+`metrics.json`+`predictions.csv`, else not a claim.
4. **DRY**: root `common_evaluator.py` is THE evaluator (scripts/audit copy is obsolete).
5. **git**: `results/`, `data/`, `logs/`, `snapshots/`, `data_cache/` are ignored; don't `git add`
   them. There is **no workforce .env committed** — copy `.env.example`.

## Env

```
conda create -f environment.yml        # or edit conda env name in scripts
cp .env.example .env                   # adjust GPU, threads
MAMBA_BACKEND=native (or triton)
```

## Quick start (canonical)

```bash
# train+eval one fold (HIER on canonical split, fold0)
bash scripts/run_canonical_lung.sh 0 hier

# run the full fair protocol (all methods, patient-level eval)
bash scripts/run_fair_all.sh

# routing oracle v3
python diagnostics/scripts/run_routing_audit_v3.py
```

## Status on a branch

This repo is being standardized under `chore/repository-standardization-20260808`. See
`REPOSITORY_STATUS.md` and `audit/repository_cleanup/` for the census and the cleanup record.

---
*See `docs/` for ownership map, data notes, script inventory, and the config cornerstone.*