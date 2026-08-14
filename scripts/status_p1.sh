#!/usr/bin/env bash
# Read-only per-job status for the P1 batch (Lung + ESCA).
# Usage: bash scripts/status_p1.sh
set -o pipefail

LUNG_TEST_EXP=(215 202 211 205 210)
ESCA_TEST_EXP=(31 32 31 31 31)

row() {
    local d="$1" exp="$2" prc ep rows done=""
    [ -f "$d/train.log" ] && ep=$(grep -c '\[Epoch' "$d/train.log") || ep=0
    if pgrep -f "output_dir[= ]*$d" >/dev/null 2>&1; then prc="RUNNING"; else prc="idle"; fi
    rows=$(python3 -c "import csv;print(len([r for r in csv.DictReader(open('$d/predictions.csv'))]))" 2>/dev/null)
    [ -f "$d/metrics.json" ] && [ -f "$d/predictions.csv" ] && done=" metrics+preds(${rows}/${exp})"
    echo "  $d : proc=$prc ep=$ep${done}"
}

echo "=== LUNG P1 (ier / hier / hier_identity) ==="
for route in ier hier hier_identity; do
    for fold in 0 1 2 3 4; do
        row "results/canonical/TCGA-Lung/${route}_seed42_fold${fold}" "${LUNG_TEST_EXP[$fold]}"
    done
done
echo "=== ESCA P1 (hier_identity) ==="
for fold in 0 1 2 3 4; do
    row "results/canonical/TCGA-ESCA/hier_identity_seed42_fold${fold}" "${ESCA_TEST_EXP[$fold]}"
done
echo "=== LOG tails ==="
tail -n 3 logs/P1_lung.log 2>/dev/null
tail -n 3 logs/P1_esca.log 2>/dev/null