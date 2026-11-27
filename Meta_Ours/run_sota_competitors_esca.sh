#!/bin/bash
# run_sota_competitors_esca.sh
# Run remaining SOTA competitor models sequentially on TCGA-ESCA folds 0-4.

WORKSPACE="/home/minhtt/Gmmamba_ours"
EPOCHS=100

# 1. Remaining Fold 0 methods (TransMIL and MambaMIL are already done today)
FOLD_0_METHODS=("GMMamba" "DSMIL" "ACMIL" "IBMIL")
for method in "${FOLD_0_METHODS[@]}"; do
    echo "=== [$(date '+%H:%M:%S')] Starting $method Fold 0 ==="
    bash "${WORKSPACE}/run_one_baseline_esca.sh" "$method" 0 "$EPOCHS"
    echo "=== [$(date '+%H:%M:%S')] Completed $method Fold 0 ==="
done

# 2. All methods for Folds 1 to 4
ALL_METHODS=("TransMIL" "MambaMIL" "GMMamba" "DSMIL" "ACMIL" "IBMIL")
for fold in 1 2 3 4; do
    for method in "${ALL_METHODS[@]}"; do
        echo "=== [$(date '+%H:%M:%S')] Starting $method Fold $fold ==="
        bash "${WORKSPACE}/run_one_baseline_esca.sh" "$method" "$fold" "$EPOCHS"
        echo "=== [$(date '+%H:%M:%S')] Completed $method Fold $fold ==="
    done
done

echo "=== All SOTA Competitor runs completed successfully ==="
