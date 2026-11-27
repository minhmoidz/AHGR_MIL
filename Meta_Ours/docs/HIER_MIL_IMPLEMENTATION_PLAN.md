# HIER-MIL Phase 2: Ablation Studies Implementation Plan

This implementation plan details the strategy to execute **Phase 2: Core Ablation Studies** on the server, following the successful completion of Phase 1 5-fold cross-validation on the TCGA-Lung dataset.

---

## User Review Required

> [!IMPORTANT]
> **1. Evaluating Ablation Studies on Fold 0**
> To optimize server computation time and focus resources, all ablation models will be evaluated on **Fold 0** of the TCGA-Lung dataset.
> * **Rationale:** Fold 0 is our highly validated standard benchmark. Because of the early stopping logic (`patience=20`, `stop_epoch=50`), each ablation run will terminate dynamically (typically in ~50-60 epochs), taking only **1.5 to 2 hours** to complete instead of the full 4 hours.
> * **Efficiency:** Running 6 ablation models across all 5 folds would take over 120 hours. By limiting ablations to Fold 0, the entire ablation study can finish in under **12 hours**.

---

## Proposed Changes

We will create a shell script `Meta_Ours/run_p2_ablations.sh` to execute the ablation runs sequentially in the background via `nohup` (or inside our terminal).

### Ablation Matrix Design (Fold 0, TCGA-Lung)

All ablations will build upon the **+HIER-MIL** (patch-level + group-level) configuration. We will evaluate 5 critical architectural parameters:

| ID | Ablation Name | Variable | CLI Hyperparameters | Rationale |
|---|---|---|---|---|
| **Abl-1** | **Entropy Function $g(H)$** | `entropy_mode` | `--patch_entropy_mode parabola --group_entropy_mode parabola` | Linear ramp vs. parabola $4H(1-H)$ which downweights both completely certain and completely noisy areas. |
| **Abl-2** | **No Warmup Epochs** | `warmup_epochs` | `--aux_warmup_epochs 0` | Tests if auxiliary classification losses require warmup scaling or can be active from epoch 0. |
| **Abl-3a** | **Low Aux Weight ($\gamma_{low}$)** | `gamma` | `--patch_aux_gamma 0.001 --group_aux_gamma 0.001` | Tests lower regularization penalty. |
| **Abl-3b** | **High Aux Weight ($\gamma_{high}$)** | `gamma` | `--patch_aux_gamma 0.05 --group_aux_gamma 0.05` | Tests higher regularization penalty. |
| **Abl-4** | **Wider Clamp Bounds** | `w_clamp` | `--patch_w_min 0.2 --patch_w_max 3.0 --group_w_min 0.2 --group_w_max 3.0` | Tests wider routing scaling bounds `[0.2, 3.0]` instead of standard `[0.5, 2.0]`. |
| **Abl-5** | **Higher Temperature ($\tau$)** | `tau` | `--patch_tau 4.0 --group_tau 4.0` | Tests softer, more uniform entropy probability softening. |

### Runner Script Details

#### [NEW] [run_p2_ablations.sh](file:///home/minhtt/Gmmamba_ours/Meta_Ours/run_p2_ablations.sh)

The runner script will initialize the environment, set up the standard `PYTHONPATH`, and run the ablations sequentially:

```bash
#!/bin/bash
# Setup PYTHONPATH
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"

PYTHON="/opt/anaconda3/envs/gmmamba/bin/python"
FEAT="/home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features"
OUT_BASE="/home/minhtt/Gmmamba_ours/results/p2_ablations/TCGA-Lung"
SPLIT="/home/minhtt/Gmmamba_ours/splits/TCGA-Lung/fold_0.csv"

# Base common command for +HIER-MIL
BASE_HIER="run_ours.py --fold 0 --split_csv $SPLIT --feature_dir $FEAT --n_classes 2 --epoch 100 --seed 42 --use_ier_patch --use_ahgr"

mkdir -p "$OUT_BASE"
echo "=== Starting Phase 2 Ablation Studies ===" | tee -a "$OUT_BASE/ablation_summary.txt"
date | tee -a "$OUT_BASE/ablation_summary.txt"

# 1. Abl-1: Parabola Entropy routing
echo "Running Abl-1: Parabolic Entropy routing..." | tee -a "$OUT_BASE/ablation_summary.txt"
mkdir -p "$OUT_BASE/abl1_parabola"
$PYTHON $BASE_HIER --patch_entropy_mode parabola --group_entropy_mode parabola \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl1_parabola" 2>&1 | tee "$OUT_BASE/abl1_parabola/train_log.txt"

# 2. Abl-2: No Warmup Epochs
echo "Running Abl-2: No Warmup Epochs..." | tee -a "$OUT_BASE/ablation_summary.txt"
mkdir -p "$OUT_BASE/abl2_nowarmup"
$PYTHON $BASE_HIER --aux_warmup_epochs 0 \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 \
    --output_dir "$OUT_BASE/abl2_nowarmup" 2>&1 | tee "$OUT_BASE/abl2_nowarmup/train_log.txt"

# 3. Abl-3a: Low Aux Weight (gamma = 0.001)
echo "Running Abl-3a: Low Aux Weight (gamma=0.001)..." | tee -a "$OUT_BASE/ablation_summary.txt"
mkdir -p "$OUT_BASE/abl3a_lowgamma"
$PYTHON $BASE_HIER --patch_aux_gamma 0.001 --group_aux_gamma 0.001 \
    --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl3a_lowgamma" 2>&1 | tee "$OUT_BASE/abl3a_lowgamma/train_log.txt"

# 4. Abl-3b: High Aux Weight (gamma = 0.05)
echo "Running Abl-3b: High Aux Weight (gamma=0.05)..." | tee -a "$OUT_BASE/ablation_summary.txt"
mkdir -p "$OUT_BASE/abl3b_highgamma"
$PYTHON $BASE_HIER --patch_aux_gamma 0.05 --group_aux_gamma 0.05 \
    --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl3b_highgamma" 2>&1 | tee "$OUT_BASE/abl3b_highgamma/train_log.txt"

# 5. Abl-4: Wider Clamp Bounds ([0.2, 3.0])
echo "Running Abl-4: Wider Clamp Bounds ([0.2, 3.0])..." | tee -a "$OUT_BASE/ablation_summary.txt"
mkdir -p "$OUT_BASE/abl4_wideclamp"
$PYTHON $BASE_HIER --patch_w_min 0.2 --patch_w_max 3.0 --group_w_min 0.2 --group_w_max 3.0 \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl4_wideclamp" 2>&1 | tee "$OUT_BASE/abl4_wideclamp/train_log.txt"

# 6. Abl-5: Higher Softmax Temperature (tau = 4.0)
echo "Running Abl-5: Higher Softmax Temperature (tau=4.0)..." | tee -a "$OUT_BASE/ablation_summary.txt"
mkdir -p "$OUT_BASE/abl5_hightau"
$PYTHON $BASE_HIER --patch_tau 4.0 --group_tau 4.0 \
    --patch_aux_gamma 0.01 --group_aux_gamma 0.01 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 5 \
    --output_dir "$OUT_BASE/abl5_hightau" 2>&1 | tee "$OUT_BASE/abl5_hightau/train_log.txt"

echo "=== Phase 2 Ablation Studies Finished ===" | tee -a "$OUT_BASE/ablation_summary.txt"
date | tee -a "$OUT_BASE/ablation_summary.txt"
```

---

## Verification Plan

### Evaluation Metrics and Table Updating
At the completion of each run:
1. Load `predictions.csv` from `$OUT_BASE/{ablation_name}/predictions.csv`.
2. Compute AUROC, AUPRC, Macro-F1, ECE, and Brier Score programmatically using `utils/utils.py` helper functions (standardized via `Meta_Ours/evaluate_runs.py`).
3. Fill in the Ablation Table in the main project plan:

| Ablation | Hyperparameters | AUROC | AUPRC | Macro-F1 | ECE | Brier |
|---|---|---|---|---|---|---|
| **P1 +HIER (Fold 0)** | *Default (Linear, warmup=5, gamma=0.01, clamp=[0.5,2.0], tau=2.0)* | **98.46%** | **98.99%** | **90.54%** | **0.1107** | **0.1028** |
| **Abl-1 (Parabola)** | `--patch_entropy_mode parabola --group_entropy_mode parabola` | | | | | |
| **Abl-2 (No Warmup)** | `--aux_warmup_epochs 0` | | | | | |
| **Abl-3a (Low Gamma)** | `--patch_aux_gamma 0.001 --group_aux_gamma 0.001` | | | | | |
| **Abl-3b (High Gamma)** | `--patch_aux_gamma 0.05 --group_aux_gamma 0.05` | | | | | |
| **Abl-4 (Wide Clamp)** | `--patch_w_min 0.2 --patch_w_max 3.0 --group_w_min 0.2 --group_w_max 3.0` | | | | | |
| **Abl-5 (High Temperature)**| `--patch_tau 4.0 --group_tau 4.0` | | | | | |
