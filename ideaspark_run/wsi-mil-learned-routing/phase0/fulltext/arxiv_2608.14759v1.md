# Test-Time Instance Selection for Improved Whole Slide Image Analysis

paper_id: arxiv:2608.14759v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Whole slide image (WSI) analysis is a central task in computational pathology for automated diagnosis, cancer subtyping, and outcome prediction
[
19
]
. The gigapixel-scale resolution of WSIs, often containing more than 10,000 patches per slide, makes direct end-to-end processing with standard deep neural networks computationally intractable. Multiple instance learning (MIL) has thus become the predominant paradigm for WSI analysis
[
4
]
, enabling slide-level predictions without requiring exhaustive patch-level annotations.
Recent advances have improved MIL for WSI analysis along three main directions: (1) self-supervised pathology foundation models that provide robust patch embeddings
[
3
,
14
]
, (2), attention-based Transformer architectures for identifying diagnostically relevant patches
[
9
,
15
,
18
]
, and (3) state space models that facilitate efficient long sequence modeling with linear complexity
[
8
,
25
]
. However, conventional MIL pipelines process all patches during both training and inference, many of which are redundant, non-diagnostic, or weakly informative
[
10
,
19
]
. This redundancy not only increases aggregation cost, but can also dilute sparse discriminative information with noise and repetitive patterns.
To address this, recent works have proposed patch selection strategies to mitigate redundancy. For example, DC-WSI
[
13
]
and MiCo
[
12
]
use
K-Means
[
16
]
and learnable context-aware clustering, respectively, while PAMoE
[
23
]
and PANTHER
[
19
]
employ prototypes derived from foundation models or global cluster centroids.
While effective, these methods typically rely on additional training objectives, trainable selection modules, or access to training data, which limit applicability to deployed models.
This motivates a practical question:
can we improve predictive performance by mitigating patch redundancy at inference time, without retraining?
To the best of our knowledge, training-free, test-time mechanisms for MIL-based WSI inference remain underexplored.
To this end, we introduce a plug-and-play, training-free test-time instance selection (
TTIS
) framework for WSI analysis. The key insight is that a compact yet diverse subset of instances/patches can preserve essential information needed for slide-level prediction while suppressing redundancy and noise, and that such a subset can be retrieved directly at inference time using only patch embeddings from the input slide, i.e., without additional training or modification of MIL architectures.
Given a trained MIL model,
TTIS
adopts a two-stage clustering approach to capture both spatial and semantic heterogeneity, followed by a stratified sampling to select representative patches while minimizing redundancy. To further improve robustness, we draw multiple patch subsets and utilize an ensemble strategy that combines the resulting slide-level embeddings into a final slide-level representation. We validate
TTIS
by integrating it with several widely used MIL models. Experimental results across multiple cancer classification and subtyping datasets demonstrate consistent performance improvements. Our implementation will be made publicly available.

## Method

2.1
Problem Formulation
Let
I
I
denote a WSI and
Y
Y
its corresponding slide-level label. First,
I
I
is divided into a bag of
N
N
patches
𝒳
=
{
x
i
}
i
=
1
N
\mathcal{X}=\{x_{i}\}_{i=1}^{N}
, where each patch
x
i
x_{i}
represents a tissue region cropped from the WSI. Then, a feature extractor
F
​
(
⋅
)
\texttt{F}(\cdot)
transforms each patch into an embedding space, yielding the set of patch embeddings
ℋ
=
F
​
(
𝒳
)
=
{
h
i
}
i
=
1
N
\mathcal{H}=\texttt{F}(\mathcal{X)}=\{h_{i}\}_{i=1}^{N}
where
h
i
∈
ℝ
D
h
h_{i}\in\mathbb{R}^{D_{\text{h}}}
and
D
h
D_{h}
is its dimension.
An MIL module
MIL
​
(
⋅
)
\texttt{MIL}(\cdot)
aggregates
ℋ
\mathcal{H}
into a slide-level embedding
e
=
MIL
​
(
ℋ
)
∈
ℝ
D
h
e=\texttt{MIL}(\mathcal{H})\in\mathbb{R}^{D_{\text{h}}}
, which is used to produce the slide label. In practice,
N
N
can be very large, and many patches may be redundant or non-informative. Motivated by recent works on MIL that pinpoint the uneven distribution of patches, our objective is to construct an efficient and effective
TTIS
framework that identifies a compact, informative subset at inference time:
ℋ
′
=
TTIS
​
(
ℋ
)
such that
ℋ
′
⊂
ℋ
,
|
ℋ
′
|
=
M
≪
N
\mathcal{H}^{\prime}=\texttt{TTIS}(\mathcal{H})\quad\text{such that}\quad\mathcal{H}^{\prime}\subset\mathcal{H},\quad|\mathcal{H}^{\prime}|=M\ll N
(1)
where
M
M
is the subset size. We then compute
e
′
=
MIL
​
(
ℋ
′
)
∈
ℝ
D
h
e^{\prime}=\texttt{MIL}(\mathcal{H}^{\prime})\in\mathbb{R}^{D_{\text{h}}}
, that maintains or even improves the slide-level prediction compared to using the exhaustive set
ℋ
\mathcal{H}
.
An overview of our framework is illustrated in Fig.
1
.
Figure 1:
Overview of the
TTIS
framework.
2.2
Test-Time Instance Selection Framework
TTIS
operates in three steps: (1) hierarchical spatio-semantic clustering to partition patches into groups capturing both spatial organization and morphological similarity, (2) stratified deterministic sampling to select representative patches while maximizing diversity, and (3) ensemble aggregation across multiple sampling configurations to improve and stabilize predictions.
2.3
Hierarchical Spatio-Semantic Clustering
TTIS
employs a hierarchical clustering strategy to partition the patch embeddings
ℋ
\mathcal{H}
into groups that preserve both spatial coverage and semantic diversity. It utilizes a two-stage
K-Means++
[
1
]
clustering, which provides robust centroid initialization and faster convergence compared to standard
K-Means
. Specifically, we first cluster patches based on their 2D spatial coordinates into
K
1
K_{1}
clusters, capturing broad spatial organization. Within each spatial cluster, patches are further sub-clustered based on their feature embeddings into
K
2
K_{2}
sub-clusters, representing local semantic heterogeneity
[
2
]
. This hierarchical process yields a total of
K
1
×
K
2
K_{1}\times K_{2}
sub-clusters. To ensure balanced granularity at both hierarchical levels, we set
K
1
=
K
2
=
K
K_{1}=K_{2}=K
, resulting in
K
2
K^{2}
sub-clusters in total.
2.4
Stratified Sampling
Given the sub-clusters,
TTIS
conducts stratified sampling to select a compact yet diverse set of representative patches. We adopt Farthest Point Sampling (
FPS
)
[
7
]
as the core sampling method and use diverse initialization strategies to enhance representativeness.
Farthest Point Sampling
FPS
is a greedy downsampling algorithm widely applied in 3D point cloud analysis
[
17
,
22
]
. For each sub-cluster
𝒮
\mathcal{S}
,
FPS
constructs a subset
𝒬
⊂
𝒮
\mathcal{Q}\subset\mathcal{S}
by iteratively selecting the patch that is farthest from the current selected set. Formally, at iteration
t
t
with current set
𝒬
t
−
1
\mathcal{Q}_{t-1}
, the next patch is chosen as:
q
t
=
arg
​
max
s
∈
𝒮
∖
𝒬
t
−
1
⁡
min
q
∈
𝒬
t
−
1
​
‖
h
s
−
h
q
‖
2
.
q_{t}=\argmax_{s\in\mathcal{S}\setminus\mathcal{Q}_{t-1}}\ \min_{q\in\mathcal{Q}_{t-1}}||h_{s}-h_{q}||_{2}.
(2)
This procedure typically starts from an initial patch
q
1
q_{1}
, which is chosen randomly or by a deterministic rule, and repeats the above step until the target subset size is reached. This encourages broad coverage of the sub-cluster
𝒮
\mathcal{S}
, while preventing over-representation of densely clustered regions.
Starting Point Selection
FPS
is highly sensitive to starting point selection, which can yield inconsistent subsets across runs. To ensure deterministic behavior and enhance subset representativeness, we explore three deterministic initialization criteria.
First,
centroid-based
initialization selects the patch closest to each sub-cluster centroid
𝐜
\mathbf{c}
as the
FPS
starting point:
s
ctr
=
arg
​
min
s
∈
𝒮
⁡
∥
h
s
−
𝐜
∥
2
s_{\text{ctr}}=\argmin_{s\in\mathcal{S}}\lVert h_{s}-\mathbf{c}\rVert_{2}
.
Second,
attention-based
initialization leverages attention scores generated by attention-based MIL models
[
9
,
15
,
18
]
. Within each sub-cluster
𝒮
\mathcal{S}
, we select the patch with the highest attention score as the
FPS
starting point:
s
attn
=
arg
​
max
s
∈
𝒮
⁡
a
s
s_{\text{attn}}=\argmax_{s\in\mathcal{S}}a_{s}
,where
a
s
{a_{s}}
denotes the attention score assigned to patch
s
s
.
For MIL models that do not output explicit attention scores, we derive pseudo-attention scores using softmax-normalized
L
2
L_{2}
norms of the patch embeddings:
a
s
=
exp
⁡
(
∥
h
s
∥
2
)
∑
j
∈
𝒮
exp
⁡
(
∥
h
j
∥
2
)
a_{s}=\frac{\exp(\lVert h_{s}\rVert_{2})}{\sum_{j\in\mathcal{S}}\exp(\lVert h_{j}\rVert_{2})}
.
Third,
class-guided
initialization employs a pretrained pathology foundation model (e.g., TITAN
[
5
]
and MUSK
[
24
]
) to identify the most diagnostically relevant patch as the starting point for each class. Given
C
C
task-specific diagnostic categories, we define
K
K
text prompts for each class following the standard practice of
[
14
]
. A text encoder produces prompt embeddings
ℰ
=
{
e
k
(
c
)
∣
c
∈
{
1
,
…
,
C
}
,
k
∈
{
1
,
…
,
K
}
}
\mathcal{E}=\{e_{k}^{(c)}\mid c\in\{1,\ldots,C\},k\in\{1,\ldots,K\}\}
. Averaging prompt embeddings per class yields the class prototype embeddings
ℰ
¯
=
{
e
¯
(
c
)
}
c
=
1
C
\bar{\mathcal{E}}=\{\bar{e}^{(c)}\}_{c=1}^{C}
where
e
¯
(
c
)
∈
ℝ
D
t
\bar{e}^{(c)}\in\mathbb{R}^{D_{\text{t}}}
and
D
t
D_{\text{t}}
is the prompt text dimension.
For each patch
s
∈
𝒮
s\in\mathcal{S}
, we calculate the cosine similarity between its embedding
h
s
h_{s}
and each class prototype embedding:
sim
s
(
c
)
=
h
s
⋅
e
¯
(
c
)
∥
h
s
∥
2
⋅
∥
e
¯
(
c
)
∥
2
.
\text{sim}_{s}^{(c)}=\frac{h_{s}\cdot\bar{e}^{(c)}}{\lVert h_{s}\rVert_{2}\cdot\lVert\bar{e}^{(c)}\rVert_{2}}.
(3)
The patch with the highest similarity to each class
c
c
becomes the class-specific starting point:
s
cls
(
c
)
=
arg
​
max
s
∈
𝒮
⁡
sim
s
(
c
)
s_{\text{cls}}^{(c)}=\argmax_{s\in\mathcal{S}}\text{sim}_{s}^{(c)}
. This yields
C
C
class-specific starting points per sub-cluster for
FPS
.
2.5
Multi-view Test-time Ensemble
Each initialization criterion emphasizes a unique facet of tissue representations, spanning semantic representativeness (centroid), model-specific importance (attention), and diagnostic specificity (class-guided). Relying on a single criterion may discard complementary information. To maximize robustness and predictive consistency, we propose a multi-view test-time ensemble that produces a slide-level embedding for each criteria and aggregates these embeddings using softmax-normalized weights. The aggregated embedding is then fed into the classifier to produce the final slide-level prediction.
