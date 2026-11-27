# Do Histopathological Foundation Models Eliminate Batch Effects? A Comparative Study

paper_id: dblp:journals/corr/abs-2411-05489
tier: H
source_used: html_arxiv
warning: none

## Intro

Increasingly complex tasks in digital histopathology are solved by deep learning (DL) models, e.g., disease diagnosis or subtyping
[
1
,
2
,
3
,
4
,
5
,
6
,
7
]
, prediction of clinical or molecular biomarkers
[
8
,
9
,
10
,
11
]
, and outcome prognosis
[
12
,
13
,
14
,
15
]
. While the performance of supervised end-to-end models is limited by the lack of labeled training data, self-supervised learning is currently adopted as a promising solution
[
16
,
17
,
18
,
19
,
20
,
21
,
22
,
23
,
24
,
25
,
26
]
. Pretrained a plethora of unlabeled histopathology images, foundation models extract features that can be utilized to achieve excellent prediction performances for a wide variety of downstream tasks, outperforming models trained from scratch or pretrained on natural images
[
20
]
.
However, previous research
[
27
]
revealed significant differences in digital whole-slide images (WSIs) across tissue source sites (TSS), i.e., hospitals, labs, or biobanks. These disparities stem from differences in fixation and staining protocols, WSI scanners, and patient demographics, among others. Such site-specific peculiarities, also called site signatures, may correlate with labels in downstream tasks, which creates potential batch effects. It was shown that DL models directly trained on WSI patches indeed employ such batch effects for solving supervised learning tasks, leading to biased predictions and compromised generalizability across tissue source sites. This lack of robustness is potentially dangerous in high-risk diagnostic systems arising in digital histopathology.
As histopathological foundation models are trained on an excess of diverse multi-site data sets, employ augmentation strategies during pretraining, and have been reported to generalize better to unseen data
[
24
,
25
,
26
,
28
]
, one may hypothesize that they are fully immune to data biases.
In this work, we show that they are in fact
not
: all tested models are still susceptible to batch effects.
Our key findings include:
•
The feature embeddings of all foundation models contain site-specific signatures that can be accurately retrieved using linear methods. Interestingly, we observe the best-performing models according to the literature to exhibit the highest source site prediction accuracy. Figure
1
shows a preview of this result.
•
Site-specific information acts as a batch effect. Correlation between site signatures and downstream task labels may result in biased predictions and misclassifications. Commonly applied stain normalization techniques like Reinhard
[
29
]
and Macenko
[
30
]
do not sufficiently reduce such biases.
•
Distances between patches in feature space are more affected by discrepancies from the TSS rather than biological differences, which renders downstream algorithms resorting to the proximity of points, such as clustering, nearest neighbor search, or similar, as ill-posed.
•
The linear directions of the largest variance of the features exhibit high site separability, confirming that batch effects are very accessible, easily misleading supervised downstream algorithms.
•
Mitigating batch effects in feature space or during the training of foundation models is a promising research direction for improving the robustness and generalization of downstream predictors.
Figure 1
:
Accuracy scores for predicting the TSS of a patch from the feature embedding of different histopathological foundation models. We considered features of raw and stain-normalized patches
[
29
,
30
]
from two datasets: TCGA-LUSC-5 (top) with 5 and CAMELYON16 (bottom) with 2 tissue source sites. The most transparent bars represent the nearest centroid classifier, the medium transparent k-nearest neighbors, and the non-transparent bars linear probing models.
Higher accuracy indicates stronger site signatures.
The experimental details are described in Section
4.1
.
Our findings are based on several experiments that we describe in the remainder of the paper. After discussing relevant related work in Section
2
, we provide a brief overview of the tested foundation models and the datasets we employ in Section
3
. In Section
4
, we expose batch effects in histopathological foundation models by identifying that the issuing site can be easily predicted from feature vectors and that this biases downstream tasks. We further characterize this batch effect by examining distances between patches in feature space and relating feature variance with site separability in Section
5
.

## Method

Datasets
Figure 2
:
Arbitrarily chosen patches from the TCGA-LUSC-5 dataset (left) and the CAMELYON16 dataset (right). Differences in staining are apparent, e.g., see
TSS 66
,
TSS 0
, or
TSS 1
.
We focus on studying batch effects originating from site-specific signatures in the data, e.g., variations induced by differing cutting, staining, or scanning protocols across hospitals. We used carefully composed subsets of two public multi-site histopathology datasets for our experiments:
•
TCGA-LUSC-5
. The TCGA Lung Squamous Cell Carcinoma (TCGA-LUSC) project provides H&E-stained slides containing lung squamous cell tumors
[
39
]
from various tissue source sites. We selected five of the most contributing sites: the Mayo Clinic (
TSS 22
), the International Genomics Consortium (
TSS 56
), Indivumed (
TSS 66
), the Prince Charles Hospital (
TSS 77
), and Asterand Bioscience (
TSS 85
). We sampled one diagnostic primary tumor FFPE slide ("-DX1") from up to 50 unique patients per TSS, respectively.
•
CAMELYON16
. The CAMELYON16 dataset
[
1
]
comprises 400 sentinel lymph node slides from women with breast cancer, some of which contain precisely annotated regions of lymph node metastasis regions of different sizes. The dataset was issued by two hospitals in the Netherlands: the Radboud University Medical Center (
TSS 0
) and the University Medical Center Utrecht (
TSS 1
).
We extracted patches from the slides of
256
×
256
256\times 256
pixels without overlap at 20x magnification (0.5 microns per pixel). We identified and excluded background patches via Otsu’s method
[
40
]
on slide thumbnails and applied a patch-level minimum standard deviation of 8. Each patch was labeled with the tissue source site of its slide. For CAMELYON16, we additionally labeled those patches fully inside the metastasis annotations as ’tumor’ and those fully outside as ’normal’. The resulting dataset statistics and example patches are displayed in Table
1
and Figure
2
.
We additionally aimed to assess the effect of stain normalization in combination with the foundation models, which is arguably the most popular approach intending to mitigate batch effects in histopathology (see e.g.
[
41
]
). We assessed the widely used Reinhard
[
29
]
and Macenko
[
30
]
techniques, and applied them to all patches in our datasets. As normalization targets, we used the average statistics of 500 patches randomly sampled from TCGA-LUSC-5. Example patches are displayed in Figure
7
.
As we were primarily interested in non-informative signatures like scanning and staining characteristics, we aimed for homogeneous distributions of biological metadata (e.g., diagnosis, resection site, or stage) across tissue source sites. In both datasets, all slides come from the same organ and disease entity, respectively. Additionally, we report the statistics of available clinical metadata per tissue source sites for TCGA-LUSC-5 in Table
4
. Even though the disease stages vary to some degree across TSS, the sites display similar distributions of clinical metadata.
Table 1
:
Dataset statistics, i.e., the average number of patches per slide after preprocessing. For CAMELYON16 only patches annotated as 100% tumorous or normal are considered.
Dataset
TCGA-LUSC-5
CAMELYON16
TSS 0
TSS 0
TSS 1
TSS 1
Subset
TSS 22
TSS 56
TSS 66
TSS 77
TSS 85
Normal
Tumor
Normal
Tumor
# Slides
37
41
38
44
50
150
95
89
65
# Patches per slide
7,351
2,577
2,520
11,320
6,983
6,663
9,090
9,733
10,715
# Tumor patches per slide
-
-
-
-
-
-
508
-
993
Foundation models
We used multiple publicly available histopathological foundation models (see Table
2
for an overview). They cover a broad spectrum of architectures (convolutional vs. ViTs), pretraining frameworks (SimCLR, DINO, SRCL, iBOT, DINOv2), dataset diversity (6k–1,5M WSIs), and model sizes (11M–1100M parameters).
We passed all patches from our datasets through all foundation models to obtain real-valued feature vectors from the [CLS] token representations. The patches were resized to the size expected by the respective model.
Table 2
:
Overview of analyzed histopathological foundation models.
Model
Pretraining objective
#Pretraining WSIs
Architecture
#Parameters
Feature dimension
Ciga
[
16
]
SimCLR
(400k patches)
ResNet-18
11M
512
Hipt
[
17
]
DINO
10k
ViT-S/16
21M
384
RetCCL
[
18
]
cluster-guided
contrastive
34k
ResNet-50
25M
2048
Kang-DINO
[
20
]
DINO
36k
ViT-S/8
21M
384
CTransPath
[
19
]
SRCL
34k
SWIN-T
28M
768
Phikon
[
21
]
iBOT
6k
ViT-B/16
86M
768
UNI
[
24
]
DINOv2
100k
ViT-L/16
303M
1024
ProvGigapath
[
23
]
DINOv2
171k
ViT-g/14
1100M
1536
Virchow
[
25
]
DINOv2
1.5M
ViT-H/14
631M
1280
