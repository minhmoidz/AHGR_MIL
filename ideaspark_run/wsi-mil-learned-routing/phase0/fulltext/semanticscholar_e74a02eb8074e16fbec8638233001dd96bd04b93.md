# QG-MIL: A Gated Transformer Aggregator for Domain-Agnostic Multiple Instance Learning in Medical Imaging

paper_id: semanticscholar:e74a02eb8074e16fbec8638233001dd96bd04b93
tier: T2
source_used: html_arxiv
warning: none

## Intro

Multiple Instance Learning (MIL) has become a core paradigm for
computational pathology and medical imaging tasks where slide- or patient-level labels are available but instance-level annotations are costly. Attention-based MIL methods learn to aggregate instance features by assigning weights that both drive predictions and serve as a proxy for instance importance
[
1
]
, making them attractive for clinical pipelines that require some degree of interpretability.
A well-documented failure mode of these methods is attention
concentration: the learned weights collapse onto a handful of
instances, creating attention sinks that yield overconfident
predictions and degrade generalization across cohorts and imaging sources
[
2
]
.
Existing remedies operate at the training level (attention masking
[
2
]
, self-supervised
pretraining
[
3
]
, or teacher-student distillation
[
4
,
5
]
). While effective, they often introduce additional stages or auxiliary losses that complicate the overall pipeline.
Rather than regularizing attention after the fact, we redesign the aggregation module itself so that concentrated attention is structurally discouraged. Our initial observation is that attention concentration in MIL closely resembles the information collapse phenomenon recently investigated in large-scale language models
[
6
]
, where gating and normalization inside the attention block have proven effective countermeasures.
Therefore, we translate these ideas into a compact MIL aggregator QG-MIL (Qwen Gated Multiple Instance Learning) that slots into any existing pipeline as a drop-in replacement in standard MIL setups, with no extra training stages or loss terms.
A key point of this work is domain agnosticism. MIL problems in medical imaging range from gigapixel whole-slide images with thousands of patches to blood-smear analysis with hundreds of single-cell instances. An aggregation module that works well in one regime but not the other is of limited practical value. Therefore, we evaluate QG-MIL on both pathology and hematology benchmarks, using the same architecture and hyperparameters throughout, to stress-test
generalization across fundamentally different bag sizes and imaging modalities.
Our main contributions are:
•
We propose QG-MIL, a gated transformer aggregation
module for MIL that mitigates attention concentration through
architectural design alone, without auxiliary losses or
multi-stage training, along with implementation code.
•
We evaluate QG-MIL on six benchmarks across pathology and
hematology, showing consistent improvements in predictive
performance, attention distribution, and localization
quality with the QG-MIL model and its ablations.
•
We provide ablation studies isolating each design choice and show the impact of the cohort size and model depth on ablation performances.

## Method

In MIL, each sample is a bag
ℬ
=
{
x
i
}
i
=
1
N
\mathcal{B}=\{x_{i}\}_{i=1}^{N}
with instance features
x
i
∈
ℝ
d
x_{i}\in\mathbb{R}^{d}
and a single bag label
y
y
. QG-MIL maps instances in a bag to a shared latent space, processes them with
L
L
stacked gated transformer blocks, and aggregates them through gated attention pooling to obtain a bag representation for classification. We denote
W
p
W_{p}
as the input projection;
Q
Q
,
K
K
, and
V
V
as the query, key, and value projections;
A
A
as the attention weights;
Z
Z
as the attention output before gating;
O
O
as the gated attention output; and
W
o
W_{o}
as the output projection.
Instances are first projected to dimension
D
D
, yielding projected instance embeddings
h
h
h
i
=
Dropout
⁡
(
RMSNorm
⁡
(
W
p
​
x
i
)
)
,
H
=
[
h
1
;
…
;
h
N
]
∈
ℝ
N
×
D
.
h_{i}=\mathrm{Dropout}\big(\mathrm{RMSNorm}(W_{p}x_{i})\big),\qquad H=[h_{1};\dots;h_{N}]\in\mathbb{R}^{N\times D}.
(1)
For each block, linear projections produce
𝒬
,
𝒦
,
𝒱
\mathcal{Q},\mathcal{K},\mathcal{V}
, which are reshaped into multihead form with per-head dimension
d
h
d_{h}
such that
D
=
H
​
d
h
D=Hd_{h}
. Queries and keys are normalized per head for stability (
Q
^
,
K
^
\widehat{Q}\ ,\widehat{K}
), and scaled dot-product attention is computed as
S
=
Q
^
​
K
^
⊤
d
h
,
A
=
softmax
⁡
(
S
)
.
S=\frac{\widehat{Q}\,\widehat{K}^{\top}}{\sqrt{d_{h}}},\qquad A=\mathrm{softmax}(S).
(2)
The attention output of head
h
h
for token
i
i
is
Z
i
,
h
,
:
=
A
i
,
h
V
⋅
,
h
,
:
∈
ℝ
d
h
Z_{i,h,:}=A_{i,h}V_{\cdot,h,:}\in\mathbb{R}^{d_{h}}
.
Gating is applied to
Z
Z
before the output projection. Crucially, the gate activations are computed via dedicated learnable linear projections parameterized by weights
W
g
,
h
W_{g,h}
.
In the headwise formulation, the gate is computed via a projection to a scalar:
z
i
,
h
=
W
g
,
h
Z
i
,
h
,
:
,
g
i
,
h
=
σ
(
z
i
,
h
)
z_{i,h}=W_{g,h}Z_{i,h,:},\qquad g_{i,h}=\sigma(z_{i,h})
(3)
which modulates all features uniformly:
O
i
,
h
,
:
=
g
i
,
h
Z
i
,
h
,
:
O_{i,h,:}=g_{i,h}Z_{i,h,:}
.
In the elementwise formulation, the projection maintains the feature dimension
d
h
d_{h}
,
modulating each feature independently:
O
i
,
h
,
:
=
g
i
,
h
,
:
⊙
Z
i
,
h
,
:
O_{i,h,:}=g_{i,h,:}\odot Z_{i,h,:}
.
Concatenating heads and applying the output matrix yields the block attention output, each block follows a pre-norm residual layout with a SwiGLU feed-forward network:
Attn
⁡
(
H
)
\displaystyle\mathrm{Attn}(H)
=
W
o
(
concat
h
O
:
,
h
,
:
)
,
\displaystyle=W_{o}\big(\mathrm{concat}_{h}O_{:,h,:}\big),
FFN
⁡
(
x
)
\displaystyle\mathrm{FFN}(x)
=
W
d
​
(
ϕ
⁡
(
W
g
​
x
)
⊙
W
u
​
x
)
.
\displaystyle=W_{d}\big(\phi(W_{g}x)\odot W_{u}x\big).
(4)
and updates
x
′
\displaystyle x^{\prime}
=
x
+
Dropout
⁡
(
Attn
⁡
(
Norm
⁡
(
x
)
)
)
,
x
′′
=
x
′
+
Dropout
⁡
(
FFN
⁡
(
Norm
⁡
(
x
′
)
)
)
.
\displaystyle=x+\mathrm{Dropout}\big(\mathrm{Attn}(\mathrm{Norm}(x))\big),\quad x^{\prime\prime}=x^{\prime}+\mathrm{Dropout}\big(\mathrm{FFN}(\mathrm{Norm}(x^{\prime}))\big).
(5)
Stacking
L
L
such blocks yields refined instance embeddings.
Finally, gated attention pooling aggregates the final processed instances
h
i
h_{i}
into a bag representation,
a
i
=
w
⊤
​
(
tanh
⁡
(
W
v
​
h
i
)
⊙
σ
⁡
(
W
u
​
h
i
)
)
,
α
i
=
exp
⁡
(
a
i
)
∑
j
exp
⁡
(
a
j
)
,
z
=
∑
i
α
i
​
h
i
,
a_{i}=w^{\top}\big(\tanh(W_{v}h_{i})\odot\sigma(W_{u}h_{i})\big),\qquad\alpha_{i}=\frac{\exp(a_{i})}{\sum_{j}\exp(a_{j})},\qquad z=\sum_{i}\alpha_{i}h_{i},
(6)
and
z
z
is fed to a classification head to predict the bag label.
Based on the architecture defined above, we evaluated several ablation variants to identify potential improvements and bottlenecks:
QG-MIL Elementwise
, where gates are applied per feature dimension within each head;
QG-MIL noGate
, where attention-output gating is removed;
QG-MIL noQKnorm
, where per-head Q/K normalization is disabled;
QG-MIL LayerNorm
, where RMSNorm is replaced with LayerNorm;
QG-MIL Light
, which uses a reduced hidden dimension of 256; and
QG-MIL Deep
, which consists of four stacked layers. The standard QG-MIL model contains 9 million parameters, while the Light variant is reduced to 2.4 million.
Evaluation Data:
For histopathology, we utilize two diagnostic whole-slide datasets: MSK
[
7
]
(Breast): 130 WSIs from 78 patients, 36 with metastatic carcinoma, and LungHist700
[
8
]
(Lung): 691 images from 45 patients across normal and carcinoma classes.
Additionally, we include a prognostic benchmark: Prostate Cancer
[
9
]
(Prostate). This dataset comprises 587 biopsies from 213 initially benign patients, focusing on predicting future cancer development, cancer-free
≥
\geq
8 years versus prostate cancer within 30 months.
To assess generalizability, the Breast and Lung datasets are encoded with foundation models: UNI2-h
[
10
]
, Prov-Gigapath
[
11
]
, and CONCHv1.5
[
12
]
. The challenging prognostic prostate dataset is additionally processed with UNIv1
[
10
]
and ResNet50
[
13
]
to evaluate QG-MIL across both foundation and conventional CNN extractors.
For cell-level hematology, we evaluate on three benchmark datasets:
AML-Hehr
[
14
]
129 patients distributed in 5 classes,
APL-AML
[
15
]
106 patients grouped in 2 classes, and
cAItomorph
[
16
]
2043 patients across 8 classes. These are processed using DinoBloom
[
17
]
, a white blood cell specialized foundation model, across two encoder sizes, specifically Small and Large. All patch and cell encoders are frozen and used as static feature extractors.
