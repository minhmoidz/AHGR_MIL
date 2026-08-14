
#!/bin/bash
# run_m4_tournament.sh
# Runs the 5 variants of M4 Lung fold-0 mini-tournament.
# Max 2 runs in parallel to prevent GPU OOM.

BASE_DIR=/home/minhtt/Gmmamba_ours
PYTHONPATH=${BASE_DIR}/MambaMIL/MambaMIL
export PYTHONPATH

mkdir -p ${BASE_DIR}/results/grace_m4_lung_fold0

run_grace() {
    local CONTROL=$1
    local OUT_DIR="${BASE_DIR}/results/grace_m4_lung_fold0/primary_seed42_50ep_${CONTROL}"
    local LOG_FILE="${BASE_DIR}/results/grace_m4_lung_fold0/primary_seed42_50ep_${CONTROL}.runner.log"
    
    # Clean previous directories if they exist to prevent caching / run skip
    if [ -d "$OUT_DIR" ]; then
        echo "[$(date '+%H:%M:%S')] Clearing old directory: $OUT_DIR"
        rm -rf "$OUT_DIR"
    fi
    
    echo "[$(date '+%H:%M:%S')] START GRACE Lung fold 0 control=${CONTROL}" | tee -a "$LOG_FILE"
    
    /opt/anaconda3/envs/gmmamba/bin/python -u ${BASE_DIR}/Meta_Ours/run_ours.py \
        --fold 0 \
        --split_csv ${BASE_DIR}/splits/TCGA-Lung/fold_0.csv \
        --feature_dir ${BASE_DIR}/data/TCGA-Lung/all_features \
        --output_dir "$OUT_DIR" \
        --dataset TCGA-Lung \
        --epoch 50 \
        --seed 42 \
        --use_grace \
        --grace_mode loo_js \
        --grace_control "$CONTROL" \
        --grace_routing on \
        --grace_lambda_unc 0.05 \
        --grace_tau 1.0 \
        --grace_warmup_epochs 5 \
        --grace_alpha_floor 0.1 \
        --grace_base_ce_weight 0.1 \
        --grace_beta 1.0 \
        --grace_beta_ramp_epochs 5 \
        >> "$LOG_FILE" 2>&1
        
    local STATUS=$?
    echo "[$(date '+%H:%M:%S')] DONE  GRACE Lung fold 0 control=${CONTROL} (exit ${STATUS})" | tee -a "$LOG_FILE"
}

echo "[$(date '+%H:%M:%S')] Launching M4 Lung fold 0 tournament..."

# Group 1: none (learned) and random_reliability
run_grace none &
PID_1=$!
run_grace random_reliability &
PID_2=$!
wait $PID_1 $PID_2

# Group 2: reversed_reliability and uniform
run_grace reversed_reliability &
PID_3=$!
run_grace uniform &
PID_4=$!
wait $PID_3 $PID_4

# Group 3: no_unc_loss
run_grace no_unc_loss

echo "[$(date '+%H:%M:%S')] M4 tournament completed."
