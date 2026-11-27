#!/bin/bash
# Master runner for Phase 3B (TCGA-Lung)
# Run Baseline and HIER-MIL sequentially to avoid GPU contention.

mkdir -p /home/minhtt/Gmmamba_ours/results/p6_lung/TCGA-Lung

echo "=== Starting Phase 3B: Baseline on TCGA-Lung ==="
bash /home/minhtt/Gmmamba_ours/Meta_Ours/run_lung_5fold_baseline.sh > /home/minhtt/Gmmamba_ours/results/p6_lung/TCGA-Lung/baseline_master.log 2>&1

echo "=== Starting Phase 3B: HIER-MIL (Ours) on TCGA-Lung ==="
bash /home/minhtt/Gmmamba_ours/Meta_Ours/run_lung_5fold_p3.sh > /home/minhtt/Gmmamba_ours/results/p6_lung/TCGA-Lung/hier_master.log 2>&1

echo "=== Phase 3B: All TCGA-Lung runs completed! ==="
