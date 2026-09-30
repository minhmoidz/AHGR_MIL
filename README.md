# Minverting CSS Selection Bias via Entropy-Guided Group Reweighting in Mamba-Based WSI Classification

This repository contains the official implementation, experimental results, and paper draft for **Adaptive Hard Group Reweighting (AHGR)**, an uncertainty-aware stabilization method for Multiple Instance Learning (MIL) in Whole Slide Image (WSI) classification.

---

## 📌 Repository Structure

```
AHGR_Release/
├── code/                         # Official implementation of AHGR
│   ├── run_ours.py               # Main runner script
│   ├── core_ours.py              # Train/validation loop with AHGR loss
│   ├── ours_models/
│   │   ├── AHGR_module.py        # Entropy calculation and group reweighting
│   │   └── cross_group_attention.py  # Context-aware inter-group attention
│   └── configs/                  # Training configurations
├── paper/                        # Paper draft LaTeX source code
│   └── conference_101719.tex     # Full LaTeX manuscript
├── results/                      # Raw 5-fold cross-validation outputs
│   └── Ours-GMMamba/
│       ├── TCGA-ESCA/            # EAC vs. ESCC subtyping (UNI2-h features)
│       ├── TCGA-ESCA-ResNet18/   # EAC vs. ESCC subtyping (ResNet18 features)
│       └── TCGA-Lung/            # LUAD vs. LUSC subtyping (UNI2-h features)
├── comprehensive_benchmark_report.md  # Detailed performance analysis and SOTA comparisons
└── README.md                     # This file
```

---

## 🔬 Abstract

Whole slide image (WSI) classification requires identifying rare yet diagnostically critical tissue regions within gigapixel histology images. GMMamba addresses this by spatially grouping patches and selecting a representative query via Context-Aware Super-Token Selection (CSS), which uses L2-norm max-pooling over group embeddings. We show that this mechanism exhibits a systematic bias: after intra-group modeling, high-entropy (hard) groups carry only $0.897\times$ the feature norm of low-entropy (easy) groups, causing CSS to anchor on easy tissue in $94.1\%$ of slides. As a result, diagnostically ambiguous regions that pathologists often rely on are underrepresented in the final slide representation.

We propose Adaptive Hard Group Reweighting (AHGR), a plug-in bias-correction module inserted between group-level modeling and CSS in GMMamba. AHGR first applies cross-group attention with a supervised class token to obtain slide-aware group embeddings, then estimates predictive entropy for each group and rescales group norms to amplify uncertain tissue before CSS. This shifts the query distribution toward diagnostically informative hard groups without modifying the WSI encoder or GMMamba's core components. Across three TCGA benchmarks under patient-level 5-fold cross-validation, AHGR consistently improves GMMamba's mean AUC. On TCGA-Lung (UNI2-h), it also reduces cross-fold standard deviation from $1.15\%$ to $0.50\%$ (a $2.3\times$ reduction), while inverting the hard/easy norm ratio from $0.897\times$ to $1.278\times$ and increasing hard-group CSS selection from $5.9\%$ to $13.8\%$.

---

## ⚙️ Installation & Requirements

Ensure you have a GPU environment with CUDA 12.0+ and the following dependencies installed:

```bash
pip install torch torchvision
pip install mamba-ssm selective-scan  # required for the selective scan backbone
pip install h5py pandas scikit-learn pyyaml
```

---

## 🚀 Usage

To run the 5-fold cross-validation using the AHGR model, run the following command for each fold:

```bash
python code/run_ours.py \
    --fold 0 \
    --split_csv /path/to/splits/TCGA-Lung/fold_0.csv \
    --feature_dir /path/to/features/TCGA-Lung \
    --output_dir /path/to/results/fold_0 \
    --dataset TCGA-Lung \
    --n_classes 2 \
    --epoch 100 \
    --seed 42 \
    --use_hard_group_reweight \
    --reweight_alpha 0.5 \
    --reweight_beta 0.3 \
    --reweight_min 0.5 \
    --reweight_max 2.0 \
    --reweight_temperature 2.0 \
    --group_entropy_weight 0.01 \
    --use_cross_group_attn \
    --use_cga_cls \
    --label_smoothing 0.05
```

---

## 📊 Summary of Main Results

Detailed cross-fold mean AUC (%) $\pm$ standard deviation comparison over 5 folds:

| Method | TCGA-ESCA (UNI2-h) | TCGA-ESCA (ResNet18) | TCGA-Lung (UNI2-h) |
| :--- | :---: | :---: | :---: |
| GMMamba (Baseline) | $98.83 \pm 1.09$ | $92.00 \pm 3.39$ | $96.80 \pm 1.15$ |
| MambaMIL | $99.73 \pm 0.36$ | $95.11 \pm 2.61$ | $97.77 \pm 0.61$ |
| TransMIL | $98.92 \pm 1.30$ | $82.09 \pm 3.14$ | $97.27 \pm 0.75$ |
| **Ours (AHGR)** | **$99.47 \pm 0.51$** | **$92.74 \pm 2.58$** | **$97.05 \pm 0.50$** |

### Key Takeaways
1. **Consistency & Stability:** AHGR consistently reduces cross-fold standard deviation by **2.1×** (TCGA-ESCA) and **2.3×** (TCGA-Lung), stabilizing the selection of representative queries.
2. **Norm Bias Inversion:** Successfully inverts GMMamba's CSS selection norm ratio from $0.897\times$ (easy-biased) to $1.278\times$ (hard-amplified).
