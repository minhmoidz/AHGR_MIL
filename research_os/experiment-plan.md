# Experiment Plan — GRACE-Reg M4 Lung Fold-0

Date: 2026-07-19
Status: approved by user for one-run clean replication

## 1. Experiment objective

Does clean GRACE-Reg/no-routing preserve AUROC on TCGA-Lung fold 0 while improving calibration/threshold behavior versus the frozen P6 Lung fold-0 baseline?

## 2. Editable files

No source-code edits are planned for this run.

Editable only for logging/progress updates after the run:

- `GRACE_MIL_Q1_READINESS_AUDIT_V2.md`
- `project_state.md`
- `experiment_notes.md`
- `experiment_matrix.md`
- `evidence_ledger.md`
- `results.tsv`
- `best_result.md`
- `failed_runs.md`

## 3. Protected files

Do not modify:

- `Meta_Ours/core_ours.py`
- `Meta_Ours/run_ours.py`
- `Meta_Ours/models/grace.py`
- `Meta_Ours/tests/`
- `common_evaluator.py`
- `Meta_Ours/evaluate_runs.py`
- `data/`
- `splits/`
- `Meta_Ours/w8yi_suite/common/splits/`
- `results/p6_lung/`
- existing `results/grace_m4_lung_fold0/primary_seed42_30ep_tmux1/`
- existing `results/grace_m4_lung_fold0/control_uniform_seed42_30ep_tmux1/`
- existing `results/grace_m4_lung_fold0/control_reversed_reliability_seed42_30ep_tmux1/`

## 4. Primary metric

Primary metric: AUROC recomputed from the output `predictions.csv` where possible. During/after training, the saved `metrics.json` field `auc` is acceptable as the immediate parse target because `run_ours.py` writes the same primary AUROC field.

Parse command after run:

```bash
python - <<'PY'
import json
p='/home/minhtt/Gmmamba_ours/results/grace_m4_lung_fold0/grace_reg_no_routing_seed42_30ep/metrics.json'
print(json.load(open(p))['auc'])
PY
```

Improvement direction: maximize.

## 5. Budget

- `max_experiments`: 1
- `max_time_per_run`: 28800 seconds
- `crash_threshold`: 1

## 6. Baseline reference

Frozen same-fold P6 Lung baseline from `GRACE_MIL_Q1_READINESS_AUDIT_V2.md`:

```text
accuracy=0.893023
auroc=0.940433
auprc=0.923532
macro_f1=0.892568
ece10=0.105919
brier=0.101407
nll=1.086006
```

## 7. Experiment command

```bash
PYTHONPATH="/home/minhtt/Gmmamba_ours/Meta_Ours:/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL" \
/opt/anaconda3/envs/gmmamba/bin/python -u /home/minhtt/Gmmamba_ours/Meta_Ours/run_ours.py \
  --fold 0 \
  --split_csv /home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits/TCGA-Lung/fold_0.csv \
  --feature_dir /home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features \
  --output_dir /home/minhtt/Gmmamba_ours/results/grace_m4_lung_fold0/grace_reg_no_routing_seed42_30ep \
  --dataset TCGA-Lung \
  --n_classes 2 \
  --epoch 30 \
  --seed 42 \
  --num_workers 0 \
  --patch_aux_gamma 0 \
  --group_aux_gamma 0 \
  --use_grace \
  --grace_mode loo_js \
  --grace_control none \
  --grace_routing off \
  --grace_lambda_unc 0.05 \
  --grace_tau 1.0 \
  --grace_warmup_epochs 5 \
  --grace_alpha_floor 0.1 \
  --grace_base_ce_weight 0.1 \
  --grace_beta 1.0 \
  --grace_beta_ramp_epochs 5 \
  --grace_log_diagnostics
```
