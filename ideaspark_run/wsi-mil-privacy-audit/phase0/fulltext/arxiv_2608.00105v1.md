# What Carries the Signal in Pathology Foundation-Model Atlases? A Patient-Level Controlled Benchmark in Breast Cancer

paper_id: arxiv:2608.00105v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

The convergence of digital pathology and self-supervised learning has
produced a generation of pathology foundation models (DINOv2
(
Oquab et al., 2024
)
, Phikon
(
Filiot et al., 2023
)
, UNI
(
Chen et al., 2024
)
, CONCH
(
Lu et al., 2024
)
, Virchow
(
Vorontsov et al., 2024
)
, CHIEF
(
Wang et al., 2024a
)
, and HIPT
(
Chen et al., 2022a
)
) that learn morphologically meaningful
representations from millions of whole-slide images (WSIs). These
representations power downstream tasks from tumour subtyping to
survival prediction. Yet a fundamental question remains unanswered:
what biological programmes are encoded in the intrinsic geometry
of these latent spaces, and can we decode them without end-to-end
supervision?
Current approaches to image-genomic integration largely follow one of
two paradigms. Supervised methods train end-to-end models that predict
molecular labels from morphology
(
Schmauch et al., 2020
;
Chen et al., 2022b
;
Wang et al., 2024a
)
, collapsing
biological variation into a classification boundary. Unsupervised
methods embed images and then correlate cluster assignments or linear
projections with gene expression
(
Levy et al., 2021
;
Diao et al., 2021
)
,
but treat the embedding space as flat, ignoring the non-Euclidean
structure that arises when a high-dimensional representation is
projected to a biologically interpretable manifold.
Meanwhile, recent theoretical work on multi-resolution pathology
transformers (MRPT/HIPT) has demonstrated that hierarchical
architectures capture tissue organisation at cellular, mesoscale, and
tissue levels
(
Chen et al., 2022a
)
, while multiple-instance learning
(MIL) frameworks such as CLAM
(
Lu et al., 2021
)
and TransMIL
(
Shao et al., 2021
)
aggregate tile-level features to
slide-level predictions. These advances confirm that morphological
information is distributed across spatial scales, yet no existing
framework systematically decodes this multi-scale geometric structure
against gene expression.
Here we ask a different question. Rather than adding another
representation, resolution or backbone, we ask
which component
of such a pipeline actually carries patient-level molecular signal
,
and we answer it with the held-out patient, not the ranked gene
list, as the unit of evidence.
This distinction matters because the field’s dominant reporting
convention does not require a held-out patient at all. Counting how
many canonical driver genes appear among the FDR-significant genes of
a cohort-wide ranked list produces a headline number without ever
predicting anything for anyone. We show in
Section
2.6
that on this cohort such counts are close to
uninformative: 91.8% of
random
six-gene panels also recover
≥
\geq
5/6 “drivers”, because 98.6% of tested genes pass FDR. Any
conclusion that rests on driver counts is therefore weakly
identified, including several in the earlier version of this work.
We therefore rebuild the evaluation around a patient-level held-out
benchmark, and we place the geometric machinery in competition with
the simplest alternatives that could explain the same signal: tissue
composition, scanner and quality covariates, interpretable cell
counts, and ridge regression on the same embeddings. We allow the
answer to be negative, and it partly is.
The key contributions are as follows:
1.
A
patient-level held-out benchmark
over 11 frozen
backbones and four pre-specified gene programmes
(
44
44
backbone
×
\times
programme cells,
n
=
285
n=285
patients,
GroupKFold by patient with all preprocessing fitted inside the
fold). This replaces cohort-wide driver counting with a metric
that has a calibrated permutation null at
10,000
10{,}000
permutations.
2.
A
competing-model control suite
. Every primary claim
is tested against an intercept floor, tissue composition alone,
scanner and quality covariates alone, interpretable cell-count
features, and ridge regression on the same embeddings—not only
against shuffled or destroyed structure. This is the class of
control that distinguishes a morphology result from a composition
or scanner artefact.
3.
A
mechanistic account of why the Riemannian metric is
inert
. The earlier version of this work reported that Euclidean
distances recover equivalent driver genes, and attributed this to
the signal residing in the representations. We show the true
cause is implementational: the geodesic graph selects neighbours
with Euclidean nearest-neighbour search and only reweights the
edges it has already chosen, so the metric cannot influence chart
membership. Applied consistently—selecting neighbours
by
Riemannian distance—the geometry is measurably worse.
4.
A
negative result on the graph decoder
. Under a
patient-level held-out task, ridge regression on mean-pooled
embeddings outperforms the graph-and-metric decoder built on the
same embeddings, with the comparison’s scope stated explicitly
(
Section
2.3
).
5.
An
explicit independence boundary
. We state for each
external resource what it can and cannot validate. In
particular, the segmentation-derived cohort introduced here shares
slides with the discovery cohort and is never described as
external validation of the atlas.
6.
Retained from the original study and now reported with
patient-level context: multi-resolution atlas construction,
visual and biological grounding of atlas states, cell-type
composition analysis, and robustness analyses across stain
normalisation, tile sampling, and hyperparameters.
We apply the framework to 285 TCGA-BRCA patients with matched WSIs
and RNA-seq data. The atlas recovers four to six FDR-significant
breast-cancer driver genes and replicates
molecularly in the CPTAC-BRCA cohort (
n
=
133
n=133
). All code, pre-computed embeddings, and a reproducibility capsule
are available at
https://github.com/ChimdiWalter/Pathology_Atlas
.

## Method

4.1
Cohort and data sources
TCGA-BRCA discovery cohort.
We analysed 285 patients from The Cancer Genome Atlas Breast Invasive
Carcinoma (TCGA-BRCA) project with matched diagnostic
formalin-fixed, paraffin-embedded (FFPE) whole-slide H&E images and
RNA-seq gene expression profiles (RSEM-normalised, upper-quartile
normalised,
log
2
⁡
(
x
+
1
)
\log_{2}(x+1)
transformed). Clinical annotations
included age at diagnosis, overall survival (OS) status and time,
disease-free survival (DFS) status and time, oestrogen-receptor (ER)
status, and PAM50 intrinsic subtype.
CPTAC-BRCA replication cohort.
Molecular replication was performed using 133 patients from the
Clinical Proteomic Tumour Analysis Consortium (CPTAC) breast cancer
cohort (RNA-seq expression only, no paired WSIs).
TCGA-LUAD cross-cancer cohort.
Cross-cancer generalisability was assessed using 518 TCGA-LUAD
patients with matched WSIs and RNA-seq profiles.
Segmentation-derived cohort and its independence boundary.
Under the Aignostics Research Access Programme we additionally
obtained OpenTME spatial segmentation outputs for 1,125 TCGA-BRCA
slides from 1,054 patients (cell polygons, compartment polygons,
raster maps and per-cell readouts; 1.23 TB). We state the boundary
explicitly because it constrains every claim made from this resource.
Of these patients, 284 are the same patients used for atlas
discovery, and 770 are not (1,054
−
-
284
=
=
770; six of these
were subsequently excluded for missing clinical annotations, leaving
764 in the independent analysis set, of which 761 have GDC
STAR-Counts RNA-seq). The programme supplies
segmentation, not representations
: no embeddings, model
weights, layers or pooled features are provided for any patient.
Consequently no full-atlas external validation is possible, since the
independent patients have no embeddings from which an atlas could
be built. Analyses using this resource are described as
segmentation-derived composition analyses and are never described as
external validation of the atlas. Where the resource overlaps the
discovery cohort it shares the same slides, so it is a
re-measurement, not an independent sample.
4.2
Patient-level held-out benchmark
All primary results in this revision are produced by a single
harness, applied identically to every model family so that
comparisons are paired.
Unit and splitting.
The patient is the independent unit throughout. Predictions are
out-of-fold under
GroupKFold
with five folds, grouped by
patient, so no patient contributes to both the fit and the evaluation
of any prediction. All preprocessing—imputation, standardisation,
dimensionality reduction, and penalty selection by internal
cross-validation—is fitted inside the training fold only. Folds are
constructed once and reused across every model family, so all
contrasts are paired on identical splits.
Targets.
Four gene programmes were frozen before any model was fitted:
ER/luminal, proliferation, basal, and immune. Programme scores are
computed by
z
z
-scoring each member gene across patients and
averaging, the standard signature-score construction. Programme
membership is listed in
03_BASELINES/frozen_programmes.json
and was not revised
after inspecting any result.
Metric.
Spearman
ρ
\rho
between out-of-fold predictions and measured
programme score, computed once over all patients rather than averaged
across folds.
Permutation null.
The null permutes patient programme scores and re-runs the
identical
harness—the same folds, the same nested penalty
selection, the same preprocessing—so that any optimism introduced
by the harness is present in the null as well as in the observed
statistic. Primary nulls use
10,000
10{,}000
permutations. We note that
an earlier iteration of this analysis used 200 permutations, at which
every cell reported the floor value
p
=
0.005
p=0.005
and no cell could be
distinguished from any other; the
10,000
10{,}000
-permutation results
supersede it. Reported
p
p
-values are
(
1
+
#
{
null
≥
observed
}
)
/
(
1
+
n
perm
)
(1+\#\{{\rm null}\geq{\rm observed}\})/(1+n_{\rm perm})
, and family-wise correction
across the 44 primary cells is by Holm–Bonferroni.
Competing model families.
Every programme is predicted from each of: an intercept-only floor;
tissue composition alone (compartment relative areas); technical
covariates alone (scanner resolution, tissue area, artefact, focus
and marker quality terms); interpretable cell-count features; the
mean-pooled backbone embedding; and embedding plus composition
concatenated. The composition, technical and cell-count features are
taken from the OpenTME root tables and aggregated to the patient by
averaging across that patient’s slides.
4.3
Tile extraction and embedding
Tile extraction.
For each WSI, non-overlapping tiles of
224
×
224
224\times 224
pixels were
extracted at the second pyramid level (
∼
20
×
{\sim}20{\times}
equivalent
magnification on standard
40
×
40{\times}
scanners). Tissue content was
assessed per tile by computing the mean normalised grayscale intensity
and requiring that at least 70% of pixels fall below an intensity
threshold of 0.85 (on a 0–1 scale); tiles not meeting this criterion
were discarded. For multi-resolution analysis, tiles of the same
224
×
224
224\times 224
px size were extracted at pyramid levels
corresponding to
∼
10
×
{\sim}10{\times}
and
∼
5
×
{\sim}5{\times}
magnification, so that each tile captures a progressively larger
field of view.
Foundation model backbones.
Tile images were encoded using nine frozen pretrained backbones:
•
DINOv2 ViT-S/14 (384-dim), ViT-B/14 (768-dim), ViT-L/14
(1024-dim)
(
Oquab et al., 2024
)
•
Phikon (768-dim), Phikon-v2 (1024-dim)
(
Filiot et al., 2023
)
•
UNI (1024-dim)
(
Chen et al., 2024
)
•
CONCH (512-dim)
(
Lu et al., 2024
)
•
DINOv2+HES random projection (32-dim), DINOv2+HES trained
projection (32-dim)
All models were used in inference mode without fine-tuning. Images
were preprocessed according to each model’s standard protocol
(centre crop, ImageNet normalisation for DINOv2; model-specific
normalisation for pathology models).
Patient-level aggregation.
By default, tile embeddings were mean-pooled to produce a single
patient-level vector. For spatially-aware aggregation experiments,
we additionally computed gated-attention, graph-attention, and
top-
k
k
pooled representations (see
Section
4.7
).
Additional backbones.
Where publicly available model weights permitted, we additionally
evaluated Virchow
(
Vorontsov et al., 2024
)
, CHIEF
(
Wang et al., 2024a
)
, and UNI-v2.
4.4
Multi-resolution embedding extraction
For multi-resolution analysis, embeddings were extracted at three
spatial scales:
•
Cellular
:
224
×
224
224\times 224
px tiles at the pyramid
level closest to
20
×
20{\times}
magnification, capturing nuclear
and cell-level morphology.
•
Mesoscale
:
224
×
224
224\times 224
px tiles at the pyramid
level closest to
10
×
10{\times}
magnification, capturing glandular
patterns within a broader field of view.
•
Tissue
:
224
×
224
224\times 224
px tiles at the pyramid
level closest to
5
×
5{\times}
magnification, capturing
architectural patterns across large tissue regions.
Each scale produced an independent set of tile embeddings, which were
mean-pooled per patient. The fused representation was obtained by
concatenating the
ℓ
2
\ell_{2}
-normalised patient-level vectors from all
three scales and applying PCA to reduce the concatenated vector to
the dimensionality of the cellular-scale embedding.
4.5
Riemannian atlas construction
Atlas construction proceeds in five stages:
Chart construction.
Patient-level embeddings
{
𝐱
i
}
i
=
1
N
\{\mathbf{x}_{i}\}_{i=1}^{N}
,
𝐱
i
∈
ℝ
d
\mathbf{x}_{i}\in\mathbb{R}^{d}
, were partitioned into
K
K
overlapping coordinate
charts using spherical
k
k
-means clustering. Each chart
𝒞
k
\mathcal{C}_{k}
contains all patients within a radius
r
k
r_{k}
of the chart centroid
𝝁
k
\boldsymbol{\mu}_{k}
, where
r
k
r_{k}
is set to include all assigned
members plus a 20% overlap margin. The chart ordering value
o
¯
k
\bar{o}_{k}
is the PCA-norm of each patient’s embedding: the
L
2
L_{2}
norm of the first three principal components of the patient-level
embedding matrix, normalised to
[
0
,
1
]
[0,1]
. This ordering is computed
entirely from image embeddings without any clinical or molecular
input. The per-chart ordering
o
¯
k
\bar{o}_{k}
is the mean of the
member-level ordering values within the chart.
Graph construction.
A
k
k
-nearest-neighbour graph
𝒢
=
(
𝒱
,
ℰ
)
\mathcal{G}=(\mathcal{V},\mathcal{E})
was constructed over chart centroids in embedding space,
with
k
=
8
k=8
neighbours. Edge weights were Euclidean distances between
centroids.
Metric tensor estimation.
Within each chart, a local Riemannian metric tensor
G
k
∈
ℝ
d
′
×
d
′
G_{k}\in\mathbb{R}^{d^{\prime}\times d^{\prime}}
was estimated from the covariance of
local embedding coordinates (patient positions relative to chart
centroid), where
d
′
d^{\prime}
is the intrinsic dimensionality estimated by
PCA. Geodesic distances between charts were computed as
d
geo
​
(
i
,
j
)
=
‖
𝝁
i
−
𝝁
j
‖
G
i
​
j
d_{\text{geo}}(i,j)=\|\boldsymbol{\mu}_{i}-\boldsymbol{\mu}_{j}\|_{G_{ij}}
, where
G
i
​
j
=
(
G
i
+
G
j
)
/
2
G_{ij}=(G_{i}+G_{j})/2
is the arithmetic mean of the endpoint
metric tensors (a first-order approximation to the Fréchet mean on
the SPD manifold).
Curvature estimation.
Scalar curvature at each chart was estimated via Christoffel-symbol
approximation in local PCA coordinates. For each chart
k
k
, a
kernel-weighted local covariance matrix was computed at positions
displaced along each coordinate axis; central finite differences of
these covariance matrices yielded the three metric-gradient terms
∂
g
a
​
b
/
∂
x
c
\partial g_{ab}/\partial x^{c}
, from which Christoffel symbols and
the Riemann curvature tensor were assembled. Curvature magnitudes
are expressed in PCA-coordinate units and scale with embedding
dimension; within a given backbone, charts with positive curvature
(
κ
¯
>
0
\bar{\kappa}>0
) identify regions where the metric tensor
changes most rapidly, corresponding to geometric transition zones.
Geodesic path extraction.
Energy-minimising paths between all pairs of “terminal” charts
(charts in the lowest and highest ordering-value quintiles) were
extracted via Dijkstra’s algorithm on the metric-weighted graph.
Paths were classified as monotonic if the Spearman correlation between
chart position along the path and the image-derived ordering (PCA-norm)
exceeded
|
ρ
|
>
0.7
|\rho|>0.7
with
p
<
0.05
p<0.05
.
4.6
Manifold-guided gene discovery
Three complementary discovery modes were applied:
Transition genes.
For each edge
(
i
,
j
)
∈
ℰ
(i,j)\in\mathcal{E}
, a two-sided Mann–Whitney
U
U
test was applied to each gene, comparing expression in chart
i
i
vs. chart
j
j
. Resulting
p
p
-values were corrected across all genes
and all edges using the Benjamini–Hochberg (BH) procedure at
q
<
0.05
q<0.05
.
Monotonic genes.
For each geodesic path, Spearman rank correlation between gene
expression and chart position along the path was computed.
p
p
-values
were BH-corrected across all genes per path.
Correlation-ranked genes.
Spearman correlation between gene expression and the first principal
component (PC1) of the atlas embedding was computed.
p
p
-values were
BH-corrected across all genes.
Driver-gene evaluation.
Recovery of six canonical breast-cancer driver genes (ESR1, FOXA1,
GATA3, CDH1, MKI67, ERBB2) is retained as a descriptive historical
metric; all primary comparative conclusions use held-out patient-level
programme prediction (
Section
2.1
). A driver was
counted as “recovered” if it appeared among the FDR-significant
genes in any discovery mode.
Pathway enrichment (Path-GSEA).
For each geodesic path, MSigDB Hallmark gene-set scores
(
Liberzon et al., 2015
)
were computed per patient (mean
expression of set members) and tested for monotonic trends along the
path using Spearman correlation with BH correction.
4.7
Spatially-aware tile aggregation
Five aggregation strategies were compared:
Mean pooling.
𝐱
¯
=
1
T
​
∑
t
=
1
T
𝐱
t
\bar{\mathbf{x}}=\frac{1}{T}\sum_{t=1}^{T}\mathbf{x}_{t}
.
Gated attention pooling.
Attention weights
a
t
=
softmax
​
(
𝐰
⊤
​
tanh
⁡
(
𝐕𝐱
t
)
⊙
sigm
​
(
𝐔𝐱
t
)
)
a_{t}=\text{softmax}(\mathbf{w}^{\top}\tanh(\mathbf{V}\mathbf{x}_{t})\odot\text{sigm}(\mathbf{U}\mathbf{x}_{t}))
were computed, and the
patient representation was
𝐱
¯
=
∑
t
a
t
​
𝐱
t
\bar{\mathbf{x}}=\sum_{t}a_{t}\mathbf{x}_{t}
(
Ilse et al., 2018
)
. Parameters
𝐰
,
𝐕
,
𝐔
\mathbf{w},\mathbf{V},\mathbf{U}
were set by norm-based
initialisation (no training).
Graph attention pooling.
A
k
k
-NN graph (
k
=
8
k=8
) was constructed over tile spatial coordinates
(centroid positions in the WSI). Two hops of message passing were
applied, where each tile aggregated features from its spatial
neighbours weighted by cosine similarity in embedding space.
Attention-weighted readout produced the patient-level vector.
Top-
k
k
pooling.
The 50 tiles with highest embedding-norm variance were selected, and
their embeddings were mean-pooled.
Coordinate-aware pooling.
Tile embeddings were weighted by a spatial kernel (Gaussian,
σ
=
\sigma=
slide width
/
4
/4
) centred on the slide centroid, downweighting
peripheral tiles.
4.8
Visual grounding
Prototype retrieval.
For each atlas chart, the five patients closest to the chart centroid
in embedding space were identified. For each patient, tile-level
embeddings were loaded and the tile whose embedding was nearest to
the patient mean was selected. The corresponding tile image was
extracted from the TCGA-BRCA whole-slide image (SVS format) via
OpenSlide, using the same pyramid level and tissue-filtered grid as
the original tile extraction pipeline. Tiles failing a tissue
fraction threshold (
>
70
%
>70\%
of pixels below 0.85 normalised
intensity) were excluded.
Attention rollout.
For the DINOv2 ViT-B/14 backbone, attention-rollout maps were
computed by multiplying attention weight matrices across all
transformer layers. The resulting spatial attention map was overlaid
on each prototype tile as a heatmap, highlighting sub-tile regions
that contributed most to the patient embedding.
Visual interpretations are qualitative; pathologist-reviewed labels
were not available for the present analysis.
4.9
Stain normalisation
Three stain-normalisation conditions were compared:
1.
None
: raw tile images.
2.
Reinhard
(
Reinhard et al., 2001
)
: global colour
transfer matching the mean and standard deviation of each Lab
channel to a reference slide.
3.
Macenko
(
Macenko et al., 2009
)
: stain
deconvolution via singular-value decomposition, followed by
restaining with reference stain vectors.
For each condition, tile embeddings were re-extracted, patient-level
representations recomputed, and the atlas rebuilt. Driver-gene
recovery and atlas topology (Adjusted Rand Index of chart
assignments) were compared across conditions.
4.10
Null models
Five null models were constructed, each with 1,000 permutations:
1.
Shuffled linkage
: expression profiles were randomly
permuted across patients while keeping image embeddings fixed.
2.
Random embeddings
: patient embeddings were replaced
by isotropic Gaussian vectors with matched mean, variance, and
dimensionality.
3.
Permuted charts
: patient-to-chart assignments were
randomly permuted while preserving the graph structure.
4.
Rewired graph
: chart adjacency was randomly rewired
using the Maslov–Sneppen algorithm, preserving degree distribution.
5.
Random pathways
: geodesic paths were extracted from
Erdős–Rényi random graphs with matched edge density.
For each null permutation, the full gene-discovery pipeline was
rerun and the number of recovered FDR-significant driver genes was
recorded. The empirical
p
p
-value was computed with the standard
plus-one correction
p
=
(
b
+
1
)
/
(
B
+
1
)
p=(b+1)/(B+1)
, where
b
b
is the
number of null permutations achieving driver recovery
≥
\geq
the
observed value and
B
=
1,000
B=1{,}000
is the total number of permutations.
4.11
Bootstrap survival analysis
Survival analysis was performed using multivariable Cox
proportional-hazards models with three covariates: atlas PC1
(continuous, 0–1 range), age at diagnosis (standardised), and ER
status (binary). The concordance index (C-index) was estimated
from 1 000 bootstrap resamples with bias-corrected and accelerated
(BCa) 95% confidence intervals. Kaplan–Meier curves were
stratified by PC1 tertiles, and log-rank tests were computed for
the comparison of lowest vs. highest tertiles.
Model comparison was performed by nested likelihood-ratio tests:
Model 0 (age + ER), Model 1 (age + ER + PAM50), Model 2 (age + ER +
atlas PC1), Model 3 (age + ER + PAM50 + atlas PC1). The
contribution of atlas PC1 beyond PAM50 was assessed by the
likelihood-ratio test comparing Model 3 to Model 1.
4.12
Cell-type deconvolution
Cell-type composition was estimated using single-sample gene-set
enrichment analysis (ssGSEA) with curated gene-expression signatures
for the following cell types and programmes:
•
Immune
: CD8+ T cells, macrophages, B cells, NK cells
(LM22 signatures
(
Newman et al., 2015
)
).
•
Stromal
: cancer-associated fibroblasts, endothelial
cells (ESTIMATE signatures
(
Yoshihara et al., 2013
)
).
•
Proliferation
: MKI67-associated programme.
For each signature, the enrichment score was computed per patient
and correlated with atlas PC1 and PC2 (Spearman rank correlation).
4.13
Internal split validation
The 285-patient cohort was split into a 70% discovery set (
n
≈
200
n\approx 200
) and a 30% held-out set (
n
≈
85
n\approx 85
), stratified
by ER status. This split was repeated with three random seeds.
For each split, the atlas was constructed on the discovery set and
gene discovery was performed. Held-out patients were projected onto
the discovery-set atlas by assigning each to the nearest chart
centroid (Euclidean distance in embedding space). Gene-expression
patterns along atlas paths were then evaluated in the held-out set
to assess concordance with discovery-set findings.
Split stability was quantified by the Adjusted Rand Index (ARI) of
chart assignments across splits and by the Spearman correlation of
gene-level
p
p
-value rankings between discovery sets.
4.14
Parameter sensitivity analysis
Parameter sensitivity was evaluated using the DINOv2 ViT-B/14
backbone with baseline
K
=
28
K=28
,
k
graph
=
8
k_{\text{graph}}=8
,
k
metric
=
20
k_{\text{metric}}=20
. Axis sweeps varied
K
∈
{
12
,
16
,
20
,
24
,
28
,
32
}
K\in\{12,16,20,24,28,32\}
,
k
graph
∈
{
4
,
6
,
8
,
10
}
k_{\text{graph}}\in\{4,6,8,10\}
, and
k
metric
∈
{
10
,
15
,
20
,
25
}
k_{\text{metric}}\in\{10,15,20,25\}
(12 configurations
total). For each configuration, the atlas was constructed on the
full cohort and driver-gene recovery and chart Adjusted Rand Index
(ARI) relative to baseline were recorded.
4.15
Embedding dimensionality analysis
To understand why learned low-dimensional projections (DINOv2+HES,
32-dim) perform comparably to full-dimensional backbones, we computed:
•
Intrinsic dimensionality
: estimated by the maximum
likelihood estimator
(
Levina and Bickel, 2004
)
on the full
embedding set.
•
Effective rank
: the Shannon entropy of the normalised
singular values of the embedding matrix
(
Roy and Vetterli, 2007
)
.
•
Isotropy
: the ratio of the minimum to maximum
singular values, measuring how uniformly the embedding space is
utilised.
•
Representation collapse
: the fraction of variance
explained by the top-
d
′
d^{\prime}
principal components, where
d
′
=
d^{\prime}=
the
intrinsic dimensionality.
These metrics were compared across eight backbones (four frozen:
DINOv2 ViT-B/14, CONCH, Phikon, UNI; four learned: JEPA, attention
MIL, HES random, HES trained) to characterise the geometric structure
that underlies atlas-based gene discovery.
4.16
Software and reproducibility
All analyses were implemented in Python 3.12 using NumPy, SciPy,
scikit-learn, and matplotlib. Deep learning models were run via
PyTorch with the
timm
and
transformers
libraries.
WSI processing used OpenSlide. Persistent homology used GUDHI.
Code, pre-computed embeddings, and a computational reproducibility
capsule are available at
https://github.com/ChimdiWalter/Pathology_Atlas
.
