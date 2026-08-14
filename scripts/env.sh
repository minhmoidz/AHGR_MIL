#!/usr/bin/env bash
# Source this before any canonical HIER-MIL command.
export CONDA_ENV=gmmamba
export REPO=/home/minhtt/Gmmamba_ours
export PYTHONPATH="$REPO/GMMamba/GMMamba:$REPO/MambaMIL/MambaMIL:${PYTHONPATH:-}"
export SPLIT_DIR="$REPO/splits/canonical/TCGA-Lung"
export FEAT_DIR="$REPO/data/TCGA-Lung/all_features"
export MAMBA_BACKEND=native
echo "env=$CONDA_ENV | PYTHONPATH set | SPLIT_DIR=$SPLIT_DIR | FEAT_DIR=$FEAT_DIR"
