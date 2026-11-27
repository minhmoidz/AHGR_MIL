# DINOv3-MIL: Per-Kidney Multi-Label Tumour and Cyst Detection from Foundation-Model Patch Tokens on KiTS23

paper_id: arxiv:2607.22687v2
tier: T3
source_used: html_arxiv
warning: none

## Intro

Renal CT is routine in oncological work-up, and deployed classifiers are typically explained by post-hoc saliency methods whose faithfulness has been challenged
(
Adebayo et al., 2018
)
. For foundation-model patch features on volumetric CT, the aggregator choice including global pooling, attention, or prototype matching determines whether the resulting classifier is interpretable, whether it can detect small lesions, and whether the two goals trade off. Applying a ViT to 2.5D axial slices of a kidney crop produces
∼
\sim
55K patch tokens per kidney; we ask which aggregator delivers on per-kidney multi-label tumour and cyst detection.
Self-supervised vision foundation models now produce dense patch features that transfer to medical imaging without domain pre-training
(
Siméoni et al., 2025
, DINOv3;)
. Attention-based MIL
(
Ilse et al., 2018
)
aggregates patch features for whole-slide and volumetric classification with post-hoc interpretability via attention weights. Prototype-based networks
(
Chen et al., 2019
;
Ma et al., 2024
)
offer intrinsic case-based interpretability
(
Rudin, 2019
)
. Classification work on KiTS23 has been confined to mass-level binary tumour-vs-cyst given a known lesion
(
Ortlieb, 2026
)
; the per-kidney multi-label setting addressed here has not been studied.
This work makes two contributions. (i) A per-kidney multi-label tumour/cyst task on KiTS23 including healthy kidneys. (ii) A matched comparison of three aggregators on frozen DINOv3 patch features: linear probe, attention MIL, ProtoViT-style head.

## Method

From 489 KiTS23 cases
(
Heller et al., 2023
)
, kidneys were extracted by connected components, resampled to 1 mm isotropic, intensity-windowed to HU [
−
100
-100
, 400], and normalised, yielding 966 crops of 192
×
\times
192
×
\times
96 voxels with multi-label (tumour, cyst) at prevalence 0.59 and 0.37. An 80/10/10 case-level split (seed 23) gave 771/98/97 kidneys. Each kidney’s 96 axial slices were converted to 2.5D triplets, resized to 384
×
\times
384, and passed through frozen DINOv3 ViT-H/16+; we cache 576 patch tokens per slice (bf16) (Figure
1
).
Three heads share the cache. The linear probe mean-pools the 96 CLS tokens (lr 1e-3, batch 32, 100 epochs). Gated attention MIL
(
Ilse et al., 2018
)
attention-pools 96
×
\times
576 = 55,296 tokens via tanh-sigmoid streams (hidden 256, dropout 0.2; lr 5e-4, batch 4, 30 epochs with cosine annealing). The ProtoViT head
(
Ma et al., 2024
)
uses 10 prototypes (5/class) with cosine-similarity max-pooling, a class-constrained classifier, and clustering/separation losses weighted 0.8/0.08
(
Chen et al., 2019
)
, trained in three stages (5+15+5 epochs). All heads use AdamW (weight decay 1e-4) and BCEWithLogitsLoss with positive-class weighting; seed 23; thresholds tuned by Youden’s J; 1000-resample bootstrap CIs.
