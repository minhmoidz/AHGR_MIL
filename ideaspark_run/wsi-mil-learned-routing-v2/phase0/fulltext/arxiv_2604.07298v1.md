# Region-Graph Optimal Transport Routing for Mixture-of-Experts Whole-Slide Image Classification

paper_id: arxiv:2604.07298v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Whole-slide images (WSIs) contain gigapixel-scale tissue with extreme morphological and spatial heterogeneity, where diagnostically relevant evidence is often sparse and locally clustered. With the rise of pathology foundation models, it has become standard to represent a WSI as a bag of frozen patch embeddings
[
3
,
23
]
and learn a slide-level predictor under weak supervision.
Multiple Instance Learning (MIL) is the dominant framework for this setting
[
9
,
2
]
: treat each patch embedding as an instance, aggregate across the bag (one bag
per slide), and predict a slide-level label with only bag-level supervision. Typically, gated attention (ABMIL
[
9
]
) learns instance-level importance weights. Instance-level clustering (CLAM
[
13
]
) partitions instances into subgroups before pooling. Dual-stream architectures (DSMIL
[
12
]
) combine max-instance and attention pathways. Transformer-based aggregators (TransMIL
[
17
]
) model pairwise instance correlations, while low-rank approximations (ILRA
[
22
]
) improve scalability. However, all these methods share a structural limitation: every instance is processed through a single shared pathway, forcing morphologically and semantically distinct populations into a common parameter space. This conflation limits both specialisation and interpretability.
Mixture-of-Experts (MoE) methods offer a principled alternative by decomposing the shared pathway into specialised subnetworks. MAMMOTH
[
16
]
replaces linear projections in MIL aggregators with factorised mini-expert modules. PAMoE
[
21
]
uses expert choice routing supervised by tissue prototypes. Graph of Tokens
[
14
]
proposes inter-token similarity-aware routing for sparse MoE in vision. In a complementary direction, OTSurv
[
15
]
applies semi-relaxed Sinkhorn optimal transport
[
4
,
11
]
to learnable prototypes for survival prediction, showing the benefit of capacity-constrained assignment over standard attention pooling.
Despite these advances, two challenges remain underaddressed. First, unconstrained softmax dispatch in MoE imposes no constraint on aggregate routing mass: if one expert’s gating score dominates, it absorbs the majority of instances, collapsing the MoE into a near-single-pathway model
[
7
]
. Auxiliary load-balancing losses partially mitigate this but introduce a sensitive hyperparameter and provide no hard guarantee
[
19
,
24
]
. Second, patch-wise routing is typically computed per instance with limited spatial context, despite the fact that pathologically meaningful structures in WSIs are spatially coherent
[
6
]
. This can fragment neighbouring coherent patches, thus weakening interpretability and destabilising expert learning.
To address these challenges, we propose ROAM (
R
egion-graph
O
ptim
A
l-transport
M
ixture-of-experts), a spatially aware MoE-MIL aggregator that routes spatial region tokens to expert poolers via capacity-constrained entropic optimal transport.
First, ROAM compresses dense patch bags into spatial region tokens via grid binning, so routing operates on local tissue neighbourhoods rather than isolated patches. This makes routing tractable (
M
≪
N
M{\ll}N
) and better aligns assignments with spatially coherent morphology.
Second, region-to-expert assignment is formulated as an entropic optimal transport problem
[
10
,
18
]
with explicit per-slide capacity marginals. Unlike softmax dispatch, which provides no utilisation control and is prone to routing imbalance
[
7
]
, Sinkhorn enforces balanced expert load in the routing plan by construction, avoiding auxiliary load-balancing losses
[
19
]
.
Third, we interleave a lightweight graph smoothing step within unrolled Sinkhorn updates on a spatial region graph, encouraging spatially coherent routing distributions and reducing fragmentation induced by instance-independent routing
[
6
]
. Across four WSI benchmarks with frozen foundation-model embeddings, ROAM is competitive with strong MIL and MoE baselines, and on NSCLC generalisation (TCGA
→
\rightarrow
CPTAC) reaches external AUC
0.845
±
0.019
0.845\pm 0.019
.

## Method

2.1
Problem Formulation and Overview
A WSI is represented as a bag of
N
N
frozen patch embeddings and 2D coordinates
{
(
𝐱
i
,
𝐩
i
)
}
i
=
1
N
\{(\mathbf{x}_{i},\mathbf{p}_{i})\}_{i=1}^{N}
, where
𝐱
i
∈
ℝ
d
in
\mathbf{x}_{i}\in\mathbb{R}^{d_{\mathrm{in}}}
and
𝐩
i
∈
ℝ
2
\mathbf{p}_{i}\in\mathbb{R}^{2}
.
Given a slide-level label
y
y
, we predict logits
𝐲
^
\hat{\mathbf{y}}
by aggregating instance evidence with a MoE MIL aggregator. ROAM replaces patch-wise softmax dispatch with
capacity-constrained
routing on
spatial region tokens
, followed by per-expert attention pooling and expert fusion. Fig.
1
summarises ROAM: region tokenisation
→
\rightarrow
(graph-aware) capacity-constrained Sinkhorn routing
→
\rightarrow
per-expert gated-attention pooling
→
\rightarrow
expert fusion.
Figure 1:
Frozen patch embeddings are pooled into
M
M
spatial region tokens.
A routing GNN on the region graph parameterises region-to-expert costs, and Sinkhorn optimal transport routes region mass to
E
E
experts under per-slide capacity constraints (with optional graph smoothing).
Each expert performs gated-attention pooling over its routed regions, and expert outputs are fused for slide-level prediction.
2.2
Region tokenisation
We first project patch embeddings to a working dimension:
𝐡
i
=
ϕ
⁡
(
𝐱
i
)
\mathbf{h}_{i}=\phi(\mathbf{x}_{i})
, where
ϕ
:
ℝ
d
in
→
ℝ
d
\phi:\mathbb{R}^{d_{\mathrm{in}}}\rightarrow\mathbb{R}^{d}
is a lightweight MLP (linear layer, nonlinearity, and dropout).
To make routing tractable and spatially local, we compress the patch bag into
M
≪
N
M{\ll}N
region tokens
using grid binning in normalised coordinate space.
Let
ρ
⁡
(
i
)
∈
{
1
,
…
,
M
}
\rho(i)\in\{1,\dots,M\}
denote the region assignment of patch
i
i
and
R
m
=
{
i
:
ρ
⁡
(
i
)
=
m
}
R_{m}=\{i:\rho(i)=m\}
the set of patches in region
m
m
.
We compute region features, masses, and centroids:
H
m
0
=
1
|
R
m
|
​
∑
i
∈
R
m
h
i
,
A
m
=
|
R
m
|
,
𝐜
m
=
1
|
R
m
|
​
∑
i
∈
R
m
𝐩
i
.
H^{0}_{m}=\frac{1}{|R_{m}|}\sum_{i\in R_{m}}h_{i},\quad A_{m}=|R_{m}|,\quad\mathbf{c}_{m}=\frac{1}{|R_{m}|}\sum_{i\in R_{m}}\mathbf{p}_{i}.
(1)
Stacking over regions yields
H
0
∈
ℝ
M
×
d
H^{0}\in\mathbb{R}^{M\times d}
,
A
∈
ℝ
M
A\in\mathbb{R}^{M}
, and
𝐏
∈
ℝ
M
×
2
\mathbf{P}\in\mathbb{R}^{M\times 2}
.
Region tokenisation reduces the routing computation from
O
⁡
(
N
​
E
)
O(NE)
to
O
⁡
(
M
​
E
)
O(ME)
and provides routing units that correspond to local tissue neighbourhoods, which supports the spatial-coherence regularisation introduced in §
2.4
.
2.3
Capacity-Constrained Optimal Transport Routing
We assign
M
M
region tokens to
E
E
experts via entropic optimal
transport with per-slide capacity marginals.
Let
Π
∈
ℝ
+
M
×
E
\Pi\in\mathbb{R}_{+}^{M\times E}
denote the routing plan, where
Π
m
,
e
\Pi_{m,e}
is the mass routed from region
m
m
to expert
e
e
.
Routing context via spatial region graph.
We build a
k
NN
k_{\mathrm{NN}}
-nearest-neighbour graph
𝒢
s
=
(
𝒱
,
ℰ
)
\mathcal{G}_{s}=(\mathcal{V},\mathcal{E})
over region centroids
{
𝐜
m
}
\{\mathbf{c}_{m}\}
.
A two-layer GNN produces context-enriched
routing embeddings
:
𝐙
=
GNN
⁡
(
𝐇
0
,
𝒢
s
)
∈
ℝ
M
×
d
,
\mathbf{Z}=\mathrm{GNN}(\mathbf{H}^{0},\mathcal{G}_{s})\in\mathbb{R}^{M\times d},
(2)
where
𝐳
m
\mathbf{z}_{m}
denotes the
m
m
-th row of
𝐙
\mathbf{Z}
and
𝐡
m
0
\mathbf{h}^{0}_{m}
the
m
m
-th row of
𝐇
0
\mathbf{H}^{0}
.
𝐙
\mathbf{Z}
is used
only
to parameterise routing costs; experts
aggregate content features
𝐇
0
\mathbf{H}^{0}
in §
2.5
.
Transport cost.
Each expert
e
e
has a learnable prototype
𝝁
e
∈
ℝ
d
\boldsymbol{\mu}_{e}\in\mathbb{R}^{d}
.
The region-to-expert cost is cosine dissimilarity between the routing
embedding and the prototype:
C
m
,
e
=
1
−
cos
⁡
(
𝐳
m
,
𝝁
e
)
.
C_{m,e}=1-\cos(\mathbf{z}_{m},\,\boldsymbol{\mu}_{e}).
(3)
Let
𝐂
∈
ℝ
M
×
E
\mathbf{C}\in\mathbb{R}^{M\times E}
denote the cost matrix with
entries
C
m
,
e
C_{m,e}
.
Entropic OT with capacity marginals.
We set region supply masses
𝐫
∈
Δ
M
\mathbf{r}\in\Delta_{M}
with
r
m
∝
A
m
r_{m}\propto A_{m}
(normalised) and expert capacities
𝐪
∈
Δ
E
\mathbf{q}\in\Delta_{E}
as
q
e
=
1
/
E
q_{e}=1/E
.
The routing plan is obtained by:
Π
⋆
=
arg
⁡
min
Π
≥
0
​
⟨
Π
,
𝐂
⟩
+
ε
​
∑
m
,
e
Π
m
,
e
​
(
log
⁡
Π
m
,
e
−
1
)
s.t.
Π
​
𝟏
=
𝐫
,
Π
⊤
​
𝟏
=
𝐪
,
\Pi^{\star}=\arg\min_{\Pi\geq 0}\;\langle\Pi,\mathbf{C}\rangle+\varepsilon\sum_{m,e}\Pi_{m,e}(\log\Pi_{m,e}-1)\quad\text{s.t.}\quad\Pi\mathbf{1}=\mathbf{r},\;\Pi^{\top}\mathbf{1}=\mathbf{q},
(4)
solved by Sinkhorn scaling.
The key property is the column marginal
Π
⊤
​
𝟏
=
𝐪
\Pi^{\top}\mathbf{1}=\mathbf{q}
: it constrains per-slide expert load
in the dense routing plan
Π
⋆
\Pi^{\star}
.
In contrast, softmax dispatch normalises locally per region and imposes
no constraint on aggregate utilisation; if one expert achieves slightly
higher affinity, it can absorb the majority of routing mass, a
self-reinforcing dynamic that leads to routing
collapse
[
7
]
.
ROAM enforces balanced utilisation without auxiliary load-balancing
losses and their sensitive
hyperparameters
[
19
]
.
2.4
Graph-Regularised Sinkhorn Iterations
Capacity-constrained OT balances expert load but is agnostic to spatial
layout: adjacent regions in the same tumour nest may split across
experts.
To promote spatially coherent assignments, we interleave a graph
diffusion step within the Sinkhorn iterations.
After each row–column projection pair, we smooth the log-transport plan
over
𝒢
s
\mathcal{G}_{s}
:
log
Π
m
,
:
←
(
1
−
λ
s
)
log
Π
m
,
:
+
λ
s
∑
n
∈
𝒩
⁡
(
m
)
w
m
​
n
log
Π
n
,
:
,
\log\Pi_{m,:}\leftarrow(1-\lambda_{s})\,\log\Pi_{m,:}+\lambda_{s}\sum_{n\in\mathcal{N}(m)}w_{mn}\,\log\Pi_{n,:},
(5)
where
𝒩
⁡
(
m
)
\mathcal{N}(m)
denotes the spatial neighbours of region
m
m
(excluding
m
m
itself),
w
m
​
n
∝
exp
(
−
∥
𝐜
m
−
𝐜
n
∥
2
2
/
τ
)
w_{mn}\propto\exp(-\|\mathbf{c}_{m}-\mathbf{c}_{n}\|_{2}^{2}/\tau)
with
τ
>
0
\tau>0
are heat-kernel edge weights normalised so that
∑
n
∈
𝒩
⁡
(
m
)
w
m
​
n
=
1
\sum_{n\in\mathcal{N}(m)}w_{mn}=1
, and
λ
s
∈
[
0
,
1
]
\lambda_{s}\!\in\![0,1]
controls smoothing strength.
Sinkhorn projections are then reapplied to restore marginal feasibility;
the interleaving repeats for
T
T
iterations.
This is not a modified OT objective but a
routing regulariser
that biases iterates toward spatially smooth plans while preserving the
capacity marginals through re-projection.
Setting
λ
s
=
0
\lambda_{s}{=}0
recovers standard Sinkhorn, isolating the
effect of spatial regularisation in ablations (§
4
).
2.5
Sparse Dispatch and Expert Aggregation
Top-
k
k
sparsification.
We retain the
k
k
largest entries per row of
Π
⋆
\Pi^{\star}
and rescale
them to preserve the row marginal
r
m
r_{m}
:
γ
m
,
e
=
{
r
m
​
Π
m
,
e
⋆
/
∑
e
′
∈
top
​
-
​
k
​
(
m
)
Π
m
,
e
′
⋆
if
​
e
∈
top
​
-
​
k
​
(
m
)
,
0
otherwise
,
\gamma_{m,e}=\begin{cases}r_{m}\,\Pi^{\star}_{m,e}\Big/\!\sum_{e^{\prime}\in\mathrm{top\text{-}k}(m)}\Pi^{\star}_{m,e^{\prime}}&\text{if }e\in\mathrm{top\text{-}k}(m),\\[4.0pt]
0&\text{otherwise},\end{cases}
(6)
where
top
​
-
​
k
​
(
m
)
\mathrm{top\text{-}k}(m)
denotes the indices of the
k
k
largest
entries in
Π
⋆
m
,
:
\Pi^{\star}_{m,:}
.
This yields a sparse dispatch matrix
𝜸
∈
ℝ
+
M
×
E
\boldsymbol{\gamma}\in\mathbb{R}^{M\times E}_{+}
with at most
k
k
nonzero entries per row.
Expert
e
e
’s support set is
𝒮
e
=
{
m
∣
γ
m
,
e
>
0
}
\mathcal{S}_{e}=\{m\mid\gamma_{m,e}>0\}
.
Capacity balance holds exactly for
Π
⋆
\Pi^{\star}
and approximately after
top-
k
k
sparsification.
Per-expert gated attention pooling.
Each expert
e
e
applies an independent gated-attention
pooler
[
9
]
over its support
𝒮
e
\mathcal{S}_{e}
, operating
on content features
𝐇
0
\mathbf{H}^{0}
:
s
e
​
(
m
)
=
𝐰
e
⊤
​
[
tanh
⁡
(
𝐕
e
​
𝐡
m
0
)
⊙
σ
⁡
(
𝐔
e
​
𝐡
m
0
)
]
,
β
m
(
e
)
=
softmax
m
∈
𝒮
e
​
(
s
e
​
(
m
)
)
,
s_{e}(m)=\mathbf{w}_{e}^{\top}\!\bigl[\tanh(\mathbf{V}_{e}\mathbf{h}^{0}_{m})\odot\sigma(\mathbf{U}_{e}\mathbf{h}^{0}_{m})\bigr],\quad\beta^{(e)}_{m}=\mathrm{softmax}_{m\in\mathcal{S}_{e}}\!\bigl(s_{e}(m)\bigr),
(7)
𝐨
e
=
∑
m
∈
𝒮
e
β
m
(
e
)
​
𝐡
m
0
∈
ℝ
d
.
\mathbf{o}_{e}=\sum_{m\in\mathcal{S}_{e}}\beta^{(e)}_{m}\,\mathbf{h}^{0}_{m}\in\mathbb{R}^{d}.
(8)
Expert fusion and slide prediction.
Expert embeddings are fused via gated attention and classified:
g
e
=
softmax
e
​
(
ψ
⁡
(
𝐨
e
)
)
,
𝐨
slide
=
∑
e
=
1
E
g
e
​
𝐨
e
,
𝐲
^
=
MLP
⁡
(
𝐨
slide
)
,
g_{e}=\mathrm{softmax}_{e}\!\bigl(\psi(\mathbf{o}_{e})\bigr),\quad\mathbf{o}_{\mathrm{slide}}=\sum_{e=1}^{E}g_{e}\,\mathbf{o}_{e},\quad\hat{\mathbf{y}}=\mathrm{MLP}\!\bigl(\mathbf{o}_{\mathrm{slide}}\bigr),
(9)
where
ψ
\psi
is a lightweight gating MLP.
The full pipeline is end-to-end differentiable and trained with
cross-entropy loss.
