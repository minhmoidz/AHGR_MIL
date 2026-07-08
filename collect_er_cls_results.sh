#!/bin/bash
# Collect 5-fold AUC results for er_cls_only ablation (+ER+cls, no CGA, no LS).

BASE=/home/minhtt/Gmmamba_ours
CONFIG=er_cls_only

collect_dataset() {
    local DATASET=$1
    echo "=== ${DATASET} — ${CONFIG} ==="
    local AUCS=()
    for FOLD in 0 1 2 3 4; do
        MFILE="${BASE}/results/Ours-GMMamba/${DATASET}/fold_${FOLD}/${CONFIG}/metrics.json"
        if [ -f "$MFILE" ]; then
            AUC=$(python3 -c "import json; d=json.load(open('$MFILE')); print(f\"{d['auc']*100:.2f}\")")
            echo "  fold $FOLD: AUC=${AUC}%"
            AUCS+=("$AUC")
        else
            echo "  fold $FOLD: NOT DONE"
        fi
    done
    if [ ${#AUCS[@]} -eq 5 ]; then
        python3 -c "
import statistics
aucs = [$(IFS=,; echo "${AUCS[*]}")]
mean = statistics.mean(aucs)
std  = statistics.stdev(aucs)
print(f'  MEAN: {mean:.2f}% ± {std:.2f}%')
"
    fi
}

collect_dataset TCGA-ESCA
collect_dataset TCGA-Lung
