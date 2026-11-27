# MoEMambaMIL: Structure-Aware Selective State Space Modeling for Whole-Slide Image Analysis

paper_id: dblp:journals/corr/abs-2603-06378
tier: H
source_used: html_arxiv
warning: none

## Intro

Figure 1
:
Conceptual comparison between conventional MIL-based WSI modeling and the proposed MoEMambaMIL framework.
Figure 2
:
Overview of the proposed framework. Multi-resolution WSI patches are first organized into resolution-aware sequences and modeled by static experts to capture structural representations. A selective scan strategy is then applied to construct region-nested scans, yielding region-nested token sequences. These sequences are processed by a MoEMamba backbone with gating and routing mechanisms that dynamically dispatch tokens to Mamba experts. Finally, an attention-based MIL head aggregates token features for WSI-level prediction.
Whole-slide images (WSIs) capture diagnostic patterns across multiple spatial scales, but their gigapixel resolution necessitates Multiple Instance Learning (MIL), where thousands of patches are aggregated into a slide-level prediction. While attention-based MIL and Vision Transformers model inter-patch dependencies, their quadratic complexity limits scalability, and many methods still treat patches as an unordered set, ignoring the hierarchical and spatial organization of WSIs.
Structured State Space Models (SSMs), such as Mamba, enable linear-time long-sequence modeling, offering a promising alternative to attention. However, WSIs are inherently two-dimensional and multi-resolution, whereas SSMs operate on one-dimensional sequences. Naïvely flattening patches destroys spatial locality and obscures the hierarchical containment relationships essential for pathological interpretation.
We propose MoEMambaMIL, a structure-aware SSM framework for WSI analysis that explicitly encodes hierarchical and spatial priors. Using standard multi-resolution preprocessing, we introduce a region-nested selective scan that linearizes WSIs by recursively expanding each coarse region together with its higher-resolution descendants, producing a 1D sequence in which patches from the same anatomical region form contiguous subsequences.
On top of this scanned sequence, MoEMambaMIL decouples resolution-specific encoding from region-adaptive contextual modeling via two complementary forms of expert specialization. Static resolution experts are deterministically assigned based on patch resolution to capture scale-specific features, while dynamic sparse experts use learned token-level routing to adaptively model heterogeneous tissue semantics across regions.
By combining region-nested selective scanning with static and dynamic expert specialization, MoEMambaMIL enables efficient long-sequence modeling with linear complexity while respecting the structural organization of WSIs.
Our main contributions are:
•
Region-nested selective scanning, a structure-aware serialization of multi-resolution WSIs for state-space modeling.
•
MoEMambaMIL, a novel MIL framework that decouples resolution-aware encoding from region-adaptive contextual modeling via static and dynamic experts.
•
State-of-the-art performance on multiple WSI benchmarks with linear computational complexity.

## Method

3.1
Problem Definition
We consider whole-slide image (WSI) analysis as a multiple instance learning problem. Given a WSI
𝒲
\mathcal{W}
, we extract a multi-resolution patch hierarchy: for each resolution level
r
∈
{
1
,
…
,
R
}
r\in\{1,\dots,R\}
, we partition
𝒲
\mathcal{W}
into patches
𝒫
r
=
{
N
r
1
,
N
r
2
,
…
}
\mathcal{P}_{r}=\{N_{r}^{1},N_{r}^{2},\dots\}
and encode them into feature vectors
{
x
r
i
∈
ℝ
d
}
\{x_{r}^{i}\in\mathbb{R}^{d}\}
. The spatial containment relationship between patches at different resolutions defines a hierarchical structure: each coarse patch
N
r
i
N_{r}^{i}
spatially contains a set of finer patches
𝒞
r
+
1
​
(
N
r
i
)
⊂
𝒫
r
+
1
\mathcal{C}_{r+1}(N_{r}^{i})\subset\mathcal{P}_{r+1}
.
Our goal is to learn a function
f
:
{
𝒫
1
,
…
,
𝒫
R
}
→
𝒴
f:\{\mathcal{P}_{1},\dots,\mathcal{P}_{R}\}\rightarrow\mathcal{Y}
that maps the multi-resolution patch collection to a slide-level label
y
∈
𝒴
y\in\mathcal{Y}
, typically a diagnostic category. The core innovation lies in decoupling two complementary mechanisms: state-space models capture long-range dependencies along the scanned sequence, while mixture-of-experts enables conditional computation and expert specialization for heterogeneous diagnostic patterns.
The overall structure is shown in Figure
2
.
3.2
Region-Nested Selective Scan
WSIs exhibit a hierarchical multi-resolution structure, where coarse tissue regions spatially contain finer sub-regions and cellular details.
We formalize this structure as a multi-resolution patch hierarchy and propose a
region-nested selective scan
to linearize it into a 1-D token sequence.
Let
𝒫
1
=
{
N
1
1
,
…
,
N
1
n
1
}
\mathcal{P}_{1}=\{N_{1}^{1},\dots,N_{1}^{n_{1}}\}
denote the set of coarse-resolution patches.
For each coarse patch
N
1
i
N_{1}^{i}
, we define its child patches at higher resolutions based on spatial containment:
𝒞
2
​
(
N
1
i
)
=
{
N
2
i
,
1
,
N
2
i
,
2
,
…
}
,
\mathcal{C}_{2}(N_{1}^{i})=\{N_{2}^{i,1},N_{2}^{i,2},\dots\},
(1)
and recursively,
𝒞
3
​
(
N
2
i
,
j
)
=
{
N
3
i
,
j
,
1
,
…
,
N
3
i
,
j
,
k
}
.
\mathcal{C}_{3}(N_{2}^{i,j})=\{N_{3}^{i,j,1},\dots,N_{3}^{i,j,k}\}.
(2)
Region-nested selective scan constructs the token sequence by recursively expanding each coarse patch together with all its descendant patches in a depth-first manner.
Formally, the scanned sequence is defined as
𝒮
N
=
[
𝒯
⁡
(
N
1
1
)
,
𝒯
⁡
(
N
1
2
)
,
…
,
𝒯
⁡
(
N
1
n
1
)
]
,
\mathcal{S}_{\text{N}}=\Big[\mathcal{T}(N_{1}^{1}),\mathcal{T}(N_{1}^{2}),\dots,\mathcal{T}(N_{1}^{n_{1}})\Big],
(3)
where the expansion operator
𝒯
⁡
(
⋅
)
\mathcal{T}(\cdot)
is defined recursively as
𝒯
⁡
(
N
1
i
)
=
[
N
1
i
,
𝒯
⁡
(
N
2
i
,
1
)
,
𝒯
⁡
(
N
2
i
,
2
)
,
…
]
,
\mathcal{T}(N_{1}^{i})=\Big[N_{1}^{i},\;\mathcal{T}(N_{2}^{i,1}),\;\mathcal{T}(N_{2}^{i,2}),\;\dots\Big],
(4)
and for leaf-level patches,
𝒯
⁡
(
N
3
i
,
j
,
k
)
=
[
N
3
i
,
j
,
k
]
.
\mathcal{T}(N_{3}^{i,j,k})=[\,N_{3}^{i,j,k}\,].
(5)
This procedure produces a sequence of the form
𝒮
N
=
[
\displaystyle\mathcal{S}_{\text{N}}=\big[
N
1
1
,
N
2
1
,
1
,
N
3
1
,
1
,
1
,
…
,
\displaystyle N_{1}^{1},\;N_{2}^{1,1},\;N_{3}^{1,1,1},\;\dots,
N
2
1
,
2
,
N
3
1
,
2
,
1
,
…
,
N
1
2
,
…
]
,
\displaystyle\ \ \ \ \ \ \ \ N_{2}^{1,2},\;N_{3}^{1,2,1},\;\dots,N_{1}^{2},\;\dots\big],
(6)
where all patches belonging to the same coarse region form a contiguous subsequence.
3.3
Static and Dynamic Experts for Conditional Computation
To address the inherent heterogeneity of WSIs, we design two complementary expert mechanisms within a single end-to-end framework: (1) static experts for resolution-aware encoding, and (2) dynamic experts for content-adaptive modeling. This dual-expert design enables MoEMambaMIL to exploit both known structural priors from multi-resolution preprocessing and learned content-based specialization from data-driven routing.
3.3.1
Static Experts for Multi-Resolution Encoding
Static experts are applied prior to region-nested selective scanning, serving as resolution-specific feature encoders. Each expert is dedicated to a single resolution level and processes only tokens from that scale—a design motivated by the distinct morphological characteristics across magnifications: high-resolution patches capture fine-grained cellular details, while low-resolution ones encode global tissue architecture and spatial context.
Architecture
. We implement static experts as a collection of independent Mamba-based encoders, one for each resolution level
r
∈
{
0
,
1
,
…
,
R
−
1
}
r\in\{0,1,\ldots,R-1\}
. Each encoder consists of
L
static
L_{\text{static}}
stacked Mamba layers with residual connections and layer normalization:
MambaStack
r
=
(
LN
→
Mamba
→
Residual
)
L
static
\text{MambaStack}_{r}=\left(\text{LN}\rightarrow\text{Mamba}\rightarrow\text{Residual}\right)^{L_{\text{static}}}
(7)
Formally, given an input token
x
i
∈
ℝ
D
x_{i}\in\mathbb{R}^{D}
with resolution index
r
i
∈
{
0
,
1
,
…
,
R
−
1
}
r_{i}\in\{0,1,\ldots,R-1\}
, the static expert output is computed as:
x
~
i
=
f
r
i
static
​
(
x
i
)
=
MambaStack
r
i
​
(
x
i
)
,
\tilde{x}_{i}=f^{\text{static}}_{r_{i}}(x_{i})=\text{MambaStack}_{r_{i}}(x_{i}),
(8)
where
f
r
static
:
ℝ
D
→
ℝ
D
f^{\text{static}}_{r}:\mathbb{R}^{D}\rightarrow\mathbb{R}^{D}
denotes the expert specialized for resolution
r
r
.
Hard Assignment Routing
. Unlike dynamic routing mechanisms that learn soft assignments, static experts employ deterministic hard assignment based on the resolution metadata. Given a batch of tokens
{
x
i
}
i
=
1
N
\{x_{i}\}_{i=1}^{N}
with corresponding resolution indices
{
r
i
}
i
=
1
N
\{r_{i}\}_{i=1}^{N}
, we partition the tokens into
R
R
disjoint subsets:
𝒮
r
=
{
i
:
r
i
=
r
}
,
r
=
0
,
1
,
…
,
R
−
1
.
\mathcal{S}_{r}=\{i:r_{i}=r\},\quad r=0,1,\ldots,R-1.
(9)
Each subset
𝒮
r
\mathcal{S}_{r}
is processed independently by its corresponding expert
f
r
static
f^{\text{static}}_{r}
. This partitioning ensures that tokens from different resolutions do not interfere during the encoding phase, preserving resolution-specific inductive biases.
Implementation Details
. In practice, we implement the resolution-aware encoding efficiently by masking and gathering operations. For each resolution level
r
r
, we extract the subset of tokens belonging to that resolution, process them through the corresponding Mamba stack, and scatter the outputs back to their original positions:
X
~
[
𝒮
r
,
:
]
=
f
r
static
(
X
[
𝒮
r
,
:
]
)
,
\tilde{X}[\mathcal{S}_{r},:]=f^{\text{static}}_{r}(X[\mathcal{S}_{r},:]),
(10)
where
X
∈
ℝ
N
×
D
X\in\mathbb{R}^{N\times D}
denotes the token matrix and
X
~
\tilde{X}
denotes the encoded output.
By explicitly specializing experts to resolution-specific representations, static experts exploit the strong physical prior encoded by multi-resolution WSI preprocessing. This design enables resolution-aware feature encoding while avoiding unnecessary routing complexity at this early stage. The deterministic assignment also ensures stable gradient flow during training, as there is no discrete routing decision to optimize.
3.3.2
Dynamic Experts for Region-Aware Modeling
After region-nested selective scanning, the tokens are reorganized into a region-aware sequence that captures both local morphological patterns and global spatial relationships. On top of this scanned sequence, we employ dynamic experts implemented via a sparse mixture-of-experts (SparseMoE) mechanism integrated with Mamba layers.
Architecture
. The dynamic expert module consists of
L
dyn
L_{\text{dyn}}
MoE-Mamba blocks, each containing two sub-layers: (1) a standard Mamba layer for sequential modeling, and (2) a SparseMoE layer for conditional computation. Both sub-layers employ pre-normalization and residual connections:
h
(
l
)
=
h
(
l
−
1
)
+
Mamba
​
(
LN
​
(
h
(
l
−
1
)
)
)
,
h^{(l)}=h^{(l-1)}+\text{Mamba}\left(\text{LN}(h^{(l-1)})\right),
(11)
h
(
l
+
1
)
=
h
(
l
)
+
SparseMoE
​
(
LN
​
(
h
(
l
)
)
)
.
h^{(l+1)}=h^{(l)}+\text{SparseMoE}\left(\text{LN}(h^{(l)})\right).
(12)
Gating Mechanism
. Unlike static experts, dynamic experts are shared across all regions and resolutions. A lightweight gating network performs token-level routing, assigning each token to a small subset of
k
k
experts (out of
E
E
total experts) based on its content. The gating network is implemented as a single linear projection:
g
i
=
W
g
​
x
~
i
+
b
g
∈
ℝ
E
,
g_{i}=W_{g}\tilde{x}_{i}+b_{g}\in\mathbb{R}^{E},
(13)
where
W
g
∈
ℝ
E
×
D
W_{g}\in\mathbb{R}^{E\times D}
and
b
g
∈
ℝ
E
b_{g}\in\mathbb{R}^{E}
are learnable parameters.
Top-K Sparse Routing
. To enable sparse computation, we select only the top-
k
k
experts with the highest gating scores for each token:
ℰ
i
=
TopK
​
(
g
i
,
k
)
=
{
e
1
,
e
2
,
…
,
e
k
}
,
\mathcal{E}_{i}=\text{TopK}(g_{i},k)=\{e_{1},e_{2},\ldots,e_{k}\},
(14)
where
ℰ
i
\mathcal{E}_{i}
denotes the set of selected expert indices for token
i
i
. The routing weights are computed by applying softmax over the selected experts:
α
i
,
e
=
exp
⁡
(
g
i
,
e
)
∑
e
′
∈
ℰ
i
exp
⁡
(
g
i
,
e
′
)
,
e
∈
ℰ
i
.
\alpha_{i,e}=\frac{\exp(g_{i,e})}{\sum_{e^{\prime}\in\mathcal{E}_{i}}\exp(g_{i,e^{\prime}})},\quad e\in\mathcal{E}_{i}.
(15)
Note that when
k
=
1
k=1
, the routing weight degenerates to
α
i
,
e
=
1
\alpha_{i,e}=1
for the single selected expert, reducing to hard routing.
Expert Architecture
. Each dynamic expert
f
e
dyn
f^{\text{dyn}}_{e}
is implemented as a Mamba-based module with layer normalization and residual connection:
f
e
dyn
​
(
x
)
=
x
+
Mamba
e
​
(
LN
e
​
(
x
)
)
,
f^{\text{dyn}}_{e}(x)=x+\text{Mamba}_{e}(\text{LN}_{e}(x)),
(16)
where
Mamba
e
\text{Mamba}_{e}
and
LN
e
\text{LN}_{e}
denote the expert-specific Mamba layer and layer normalization, respectively. This design allows each expert to specialize in capturing different sequential patterns while maintaining the state-space modeling capability.
Sparse Computation
. The final output for each token is computed as a weighted combination of the selected expert outputs:
y
i
=
∑
e
∈
ℰ
i
α
i
,
e
⋅
f
e
dyn
​
(
x
~
i
)
.
y_{i}=\sum_{e\in\mathcal{E}_{i}}\alpha_{i,e}\cdot f^{\text{dyn}}_{e}(\tilde{x}_{i}).
(17)
To achieve true sparse computation, we implement expert-wise token routing rather than token-wise expert evaluation. Specifically, for each expert
e
e
, we gather all tokens routed to it:
𝒯
e
=
{
i
:
e
∈
ℰ
i
}
,
\mathcal{T}_{e}=\{i:e\in\mathcal{E}_{i}\},
(18)
process them in a single batched forward pass through
f
e
dyn
f^{\text{dyn}}_{e}
, and scatter the weighted outputs back to the corresponding positions. This implementation avoids redundant computation and enables efficient GPU utilization.
3.3.3
Load Balancing Regularization
A well-known challenge in training MoE models is expert collapse, where the gating network converges to routing all tokens to a small subset of experts, leaving other experts underutilized. To prevent this degenerate behavior, we adopt a standard load-balancing regularization that encourages uniform expert utilization across tokens.
For each expert
e
e
, we define two metrics:
Importance
p
¯
e
\bar{p}_{e}
:
the average routing probability assigned to expert
e
e
across all tokens:
p
¯
e
=
1
B
​
N
​
∑
b
=
1
B
∑
i
=
1
N
p
b
,
i
,
e
,
p
b
,
i
,
e
=
softmax
​
(
g
b
,
i
)
e
.
\bar{p}_{e}=\frac{1}{BN}\sum_{b=1}^{B}\sum_{i=1}^{N}p_{b,i,e},\quad p_{b,i,e}=\text{softmax}(g_{b,i})_{e}.
(19)
Load
c
¯
e
\bar{c}_{e}
:
the fraction of tokens for which expert
e
e
is the top-1 choice:
c
¯
e
=
1
B
​
N
∑
b
=
1
B
∑
i
=
1
N
𝟙
[
arg
max
e
g
b
,
i
=
e
]
.
\bar{c}_{e}=\frac{1}{BN}\sum_{b=1}^{B}\sum_{i=1}^{N}\mathbb{1}[\arg\max_{e}g_{b,i}=e].
(20)
Auxiliary Loss
. The load-balancing loss is defined as the scaled dot product of importance and load vectors:
ℒ
balance
=
E
​
∑
e
=
1
E
p
¯
e
⋅
c
¯
e
.
\mathcal{L}_{\text{balance}}=E\sum_{e=1}^{E}\bar{p}_{e}\cdot\bar{c}_{e}.
(21)
This formulation penalizes configurations where both importance and load are concentrated on the same experts. The scaling factor
E
E
ensures that the loss magnitude is independent of the number of experts.
The final load-balancing loss becomes:
ℒ
balance
=
1
L
dyn
​
∑
l
=
1
L
dyn
ℒ
balance
(
l
)
.
\mathcal{L}_{\text{balance}}=\frac{1}{L_{\text{dyn}}}\sum_{l=1}^{L_{\text{dyn}}}\mathcal{L}^{(l)}_{\text{balance}}.
(22)
3.4
Training Objective
Slide-Level Aggregation
. Following the multiple instance learning paradigm, we aggregate token-level representations into a slide-level representation using attention-based pooling:
a
i
=
exp
⁡
(
w
⊤
​
tanh
⁡
(
V
​
h
i
)
)
∑
j
=
1
N
exp
⁡
(
w
⊤
​
tanh
⁡
(
V
​
h
j
)
)
,
a_{i}=\frac{\exp(w^{\top}\tanh(Vh_{i}))}{\sum_{j=1}^{N}\exp(w^{\top}\tanh(Vh_{j}))},
(23)
z
=
∑
i
=
1
N
a
i
​
h
i
,
z=\sum_{i=1}^{N}a_{i}h_{i},
(24)
where
V
∈
ℝ
D
′
×
D
V\in\mathbb{R}^{D^{\prime}\times D}
and
w
∈
ℝ
D
′
w\in\mathbb{R}^{D^{\prime}}
are learnable parameters, and
z
∈
ℝ
D
z\in\mathbb{R}^{D}
is the aggregated slide representation. The final prediction is obtained via a linear classifier:
y
^
=
softmax
​
(
W
cls
​
z
+
b
cls
)
.
\hat{y}=\text{softmax}(W_{\text{cls}}z+b_{\text{cls}}).
(25)
The overall training objective consists of two components:
ℒ
=
ℒ
task
+
λ
​
ℒ
balance
,
\mathcal{L}=\mathcal{L}_{\text{task}}+\lambda\mathcal{L}_{\text{balance}},
(26)
where
ℒ
task
\mathcal{L}_{\text{task}}
is the task-specific loss and
ℒ
balance
\mathcal{L}_{\text{balance}}
is the load-balancing regularization defined above.
