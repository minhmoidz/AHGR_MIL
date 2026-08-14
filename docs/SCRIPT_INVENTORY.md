# docs/SCRIPT_INVENTORY.md — scripts/ & diagnostics/scripts/ inventory

> Classification of the scripts in the repo, prepared during the 2026-08-08 cleanup. Status legend
> in `PROJECT_MAP.md`.

## Canonical (use for real runs)
| script | purpose |
|---|---|
| `scripts/run_fair_all.sh` | **MASTER** fair-protocol runner (OURS + 6 baselines, splits/canonical, UNI2-h 1536, 100ep, seed 42, patient eval) |
| `scripts/run_canonical_lung.sh` | build canonical TCGA-Lung runs (hier/ier/etc.) |
| `scripts/run_canonical_ier.sh` | IER runs |
| `scripts/run_canonical_esca.sh`, `run_canonical_esca_hier.sh` | ESCA canonical runs |
| `scripts/run_canonical_sota.sh`, `run_canonical_uniform.sh` | SOTA screen / uniform-ctrl ablations |
| `run_with_provenance.py` / `.sh` | run wrapper that writes provenance.yaml |
| `scripts/smoke_test.sh`, `scripts/maintenance/`, `scripts/collect/`, `scripts/run/`, `scripts/audit/` | support dirs |

## Analytics / audits
- `scripts/paired_bootstrap.py`, `gen_perfold_figure.py`, `gen_reliability_diagram.py`,
  `crossfit_ts.py`, `check_keys.py`, `prepare_provenance.py`, `risk_coverage.py`
  — verification/plotting helpers (patient-level metrics via `common_evaluator.py`)
- `scripts/audit/` — OLDEST audit-evaluator fork (`common_evaluator.py` dup, see
  `audit/repository_cleanup/duplicates.md`) + hundreds of run_* audit scripts → **[LEGACY/SUPPORTIVE]**

## Legacy / one-shot (do not use)
- `scripts/agent_a1..a4*.py`, `agent_r3a_*.py`, `agent_e_audit.py` — old agent scaffolding
- `run_part1.sh`, `run_part2.sh`, `run_part2_remaining.sh`, `run_multi_backbone_ls.sh`,
  `run_lung_ls_runner.sh`, `run_lung_ce_runner.sh`, `run_epsilon_ablation.py`,
  `run_selective_analysis.py`, `run_lung_test_inference_all.py` — various one-shot experiments

## Diagnostics scripts (routing oracle)
- `diagnostics/scripts/run_routing_audit_v3*.py`, `plot_audit_v2_figs.py`,
  `plot_audit_v3_figs.py`, `...` — the routing-audit engines & fig generators (v3 = current).

## Rules
1. Do not create a new runner clone; reuse `run_fair_all.sh`/`run_canonical_*` (added args).
2. Do not duplicate `common_evaluator.py`.
3. Files under `scripts/run_starved*` (if found) = dead; flag in `REPOSITORY_STATUS`.