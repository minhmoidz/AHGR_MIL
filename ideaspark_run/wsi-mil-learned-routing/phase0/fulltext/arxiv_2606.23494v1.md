# Brain-Adapter: A Dual-Stream Vision-Language MIL Framework for Comprehensive 3D CT Diagnosis of Acute Intracranial Pathologies

paper_id: arxiv:2606.23494v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Acute intracranial pathologies encompass a highly heterogeneous spectrum of lesions, presenting as critical medical emergencies that necessitate immediate triage
[
17
,
26
]
. Non-contrast computed tomography (NCCT) serves as the frontline imaging modality and is routinely reconstructed into thick-slice volumes for rapid evaluation
[
24
]
. However, the complex and diverse nature of brain lesions, coupled with the prohibitive cost of expert annotations, creates a formidable bottleneck for clinical scalability, motivating annotation-efficient and weakly supervised paradigms across medical AI
[
12
,
11
,
31
,
10
]
. Furthermore, traditional unimodal deep learning models are fundamentally constrained in this domain; they not only demand massive, exhaustively annotated datasets but also lack the broad semantic understanding required to interpret open-ended diagnostic scenarios
[
4
,
18
,
20
]
.
Medical foundation vision-language models (VLMs)
[
27
,
7
,
29
]
offer a promising paradigm to circumvent manual labeling, exhibiting remarkable semantic understanding and zero-shot transferability
[
13
,
2
,
28
]
. Yet, a fundamental dimensionality gap hinders their direct application: native 3D VLMs remain rare due to the severe scarcity of paired 3D-text corpora. Multiple Instance Learning (MIL) naturally bridges this gap by treating thick-slice 3D volumes as "bags" of 2D slices
[
22
,
1
,
18
]
, enabling the transfer of 2D VLM representations to 3D tasks
[
16
]
. Nevertheless, standard visual MIL approaches operate entirely within the visual domain without explicit semantic guidance. Consequently, they often struggle to pinpoint subtle pathologies, effectively attempting to localize lesions without prior knowledge of
what
specific diagnostic concepts to search for
[
15
,
3
,
5
]
.
To address these limitations, we propose Brain-Adapter, a unified dual-stream MIL framework that adapts 2D VLMs for 3D acute intracranial pathology diagnosis, optimized entirely using raw diagnostic reports as supervision. We first leverage a Large Language Model (LLM) to automatically distill free-text reports into structured logic-sets. An
Open-set Alignment
branch utilizes a Text-Conditioned Attention (TCA) mechanism to retrieve pathology-relevant visual features via contrastive learning. And a
Logic-set Supervision
branch acts as a visual self-learning stream, employing an attention-based MIL
[
14
]
head supervised by the LLM-extracted labels to autonomously capture intrinsic morphological patterns across slices. A consistency constraint harmonizes these streams to ensure representation coherence, reconciling explicit semantic guidance with implicit visual evidence. During inference, an
Uncertainty-Aware Refinement (UAR)
strategy dynamically fuses the dual-stream predictions, calibrating visual outputs with text-guided evidence in ambiguous cases.
We comprehensively evaluate Brain-Adapter on a real-world clinical dataset comprising complex cases. Experiments demonstrate that our method significantly outperforms state-of-the-art 3D models and standard 2D MIL approaches in multi-label classification. Moreover, to evaluate cross-domain transferability, a zero-shot abnormality detection task was conducted on the external CQ500
[
4
]
dataset, further confirming the robust generalization capabilities of our framework.

## Method

We propose
Brain-Adapter
, a framework designed to adapt the frozen 2D VLM for 3D volumetric analysis. As illustrated in Fig.
1
, the architecture bifurcates into two synergistic branches during the training phase: a TCA pathway for fine-grained Open-set Alignment, and an Attention-based MIL pathway guided by Logic-set Supervision. And during the inference phase, an UAR mechanism dynamically fuses the outputs of both branches to enhance diagnostic reliability.
Figure 1:
Overview of Brain-Adapter.
Training (Top):
LoRA-adapted slice features feed two pathways. TCA matches text embeddings with relevant slices for
Open-set Alignment
, while ABMIL aggregates features for
Logic-set Supervision
using LLM-extracted labels. A consistency loss synchronizes global representations
𝐳
\mathbf{z}
and
𝐡
0
\mathbf{h}_{0}
.
Inference (Bottom):
UAR dynamically fuses MIL predictions with prompt-based semantic scores (
S
t
​
e
​
x
​
t
S_{text}
) to rectify ambiguous cases.
2.1
Preliminaries: Structured Logic Extraction and Feature Encoding
Given a thick-slice CT scan
X
=
{
x
i
}
i
=
1
N
X=\{x_{i}\}_{i=1}^{N}
of a patient and a raw diagnostic report
R
R
, the initial objective is to obtain structured supervision and robust visual embeddings.
LLM-driven logic-set extraction.
Raw diagnostic reports
R
R
consist of the physician’s final "impression", typically presenting as unstandardized, semicolon-separated diagnostic terms. We leverage an LLM to parse this terminological diversity into a structured multi-label set
𝒴
∈
{
0
,
1
}
C
\mathcal{Y}\in\{0,1\}^{C}
(
C
=
21
C=21
). Encompassing Hemorrhagic Findings, Other Pathologies, and Etiology Context, this
Logic-set
provides the explicit ground truth for our supervised branch.
Feature encoding.
The contrastive pretraining stage of vision-language models enables the alignment of visual and textual latent spaces. To transfer the 2D biomedical representation capabilities to 3D CT volumes while preserving robust semantic reasoning, Low-Rank Adaptation (LoRA)
[
9
]
is applied to the self-attention blocks within the vision encoder, whereas the text encoder remains strictly frozen. The sequence of slice features is processed by the vision encoder
E
V
E_{V}
to generate visual embeddings
V
=
[
𝐯
1
,
…
,
𝐯
N
]
∈
ℝ
N
×
d
V=[\mathbf{v}_{1},\dots,\mathbf{v}_{N}]\in\mathbb{R}^{N\times d}
, where
𝐯
i
=
E
V
​
(
x
i
)
\mathbf{v}_{i}=E_{V}(x_{i})
. For the textual modality, both the complete raw diagnostic report and the subdivided fine-grained pathological descriptions are processed by the text encoder
E
T
E_{T}
. This yields global and fine-grained textual features
T
=
[
𝐭
0
,
𝐭
1
,
…
,
𝐭
K
]
∈
ℝ
(
K
+
1
)
×
d
T=[\mathbf{t}_{0},\mathbf{t}_{1},\dots,\mathbf{t}_{K}]\in\mathbb{R}^{(K+1)\times d}
, where
𝐭
0
\mathbf{t}_{0}
represents the embedding of the global report and
{
𝐭
k
}
k
=
1
K
\{\mathbf{t}_{k}\}_{k=1}^{K}
denotes the embeddings of the fine-grained sentences.
2.2
Open-set Alignment via Text-Conditioned Attention
Inspired by the clinical practice where radiologists examine specific slices to identify distinct pathologies, a
Text-Conditioned Attention (TCA)
mechanism is proposed to explicitly align visual regions with fine-grained pathological descriptions. For a specific pathological description
k
∈
{
1
,
…
,
K
}
k\in\{1,\dots,K\}
, the corresponding text embedding
𝐭
k
\mathbf{t}_{k}
serves as the
Query
, while the slice features
V
V
act as the
Keys
and
Values
. The pathology-specific visual representation
𝐡
k
\mathbf{h}_{k}
is aggregated as follows:
A
k
=
Softmax
​
(
𝐭
k
​
V
⊤
d
)
,
𝐡
k
=
A
k
​
V
A_{k}=\text{Softmax}\left(\frac{\mathbf{t}_{k}V^{\top}}{\sqrt{d}}\right),\quad\mathbf{h}_{k}=A_{k}V
(1)
where
A
k
∈
ℝ
1
×
N
A_{k}\in\mathbb{R}^{1\times N}
represents the attention map indicating the relevance of each slice to pathology
k
k
.
To ensure that
𝐡
k
\mathbf{h}_{k}
accurately captures the semantics of pathology
k
k
, an
InfoNCE
loss
[
21
]
is employed for fine-grained alignment. The objective maximizes the similarity between the aggregated visual feature
𝐡
k
\mathbf{h}_{k}
and the corresponding text embedding
𝐭
k
\mathbf{t}_{k}
, while distancing it from the text embeddings of other pathologies
𝐭
j
\mathbf{t}_{j}
(
j
≠
k
j\neq k
) within the set:
ℒ
a
​
l
​
i
​
g
​
n
=
−
∑
k
=
1
K
log
exp
⁡
(
cos
​
(
𝐡
k
,
𝐭
k
)
/
τ
)
∑
j
=
1
K
exp
⁡
(
cos
​
(
𝐡
k
,
𝐭
j
)
/
τ
)
\mathcal{L}_{align}=-\sum_{k=1}^{K}\log\frac{\exp(\text{cos}(\mathbf{h}_{k},\mathbf{t}_{k})/\tau)}{\sum_{j=1}^{K}\exp(\text{cos}(\mathbf{h}_{k},\mathbf{t}_{j})/\tau)}
(2)
where
cos
​
(
⋅
)
\text{cos}(\cdot)
denotes cosine similarity and
τ
\tau
is a temperature parameter. This formulation forces the model to attend to slices that strictly correspond to the provided textual description.
2.3
Logic-set Supervision for Global Aggregation
To obtain a holistic scan-level representation, we employ a gated Attention-based MIL (ABMIL)
[
14
]
aggregator. Capturing complex non-linear relations, the attention weight
a
i
a_{i}
for slice
i
i
is formulated as:
a
i
=
exp
⁡
{
𝐰
⊤
​
(
tanh
⁡
(
𝐖𝐯
i
)
⊙
σ
⁡
(
𝐔𝐯
i
)
)
}
∑
j
=
1
N
exp
⁡
{
𝐰
⊤
​
(
tanh
⁡
(
𝐖𝐯
j
)
⊙
σ
⁡
(
𝐔𝐯
j
)
)
}
a_{i}=\frac{\exp\{\mathbf{w}^{\top}(\tanh(\mathbf{W}\mathbf{v}_{i})\odot\sigma(\mathbf{U}\mathbf{v}_{i}))\}}{\sum_{j=1}^{N}\exp\{\mathbf{w}^{\top}(\tanh(\mathbf{W}\mathbf{v}_{j})\odot\sigma(\mathbf{U}\mathbf{v}_{j}))\}}
(3)
where
𝐖
,
𝐔
∈
ℝ
L
×
d
\mathbf{W},\mathbf{U}\in\mathbb{R}^{L\times d}
and
𝐰
∈
ℝ
L
\mathbf{w}\in\mathbb{R}^{L}
are learnable parameters,
⊙
\odot
is element-wise multiplication, and
σ
⁡
(
⋅
)
\sigma(\cdot)
is the sigmoid function. The global patient representation is then aggregated as
𝐳
=
∑
i
=
1
N
a
i
​
𝐯
i
\mathbf{z}=\sum_{i=1}^{N}a_{i}\mathbf{v}_{i}
.
Inspired by SuperCLIP
[
30
]
, we explicitly supervise
𝐳
\mathbf{z}
using the structured logic-set
𝒴
\mathcal{Y}
. A linear head maps
𝐳
\mathbf{z}
to class logits
𝒫
=
(
p
1
,
…
,
p
C
)
\mathcal{P}=(p_{1},\dots,p_{C})
. To mitigate the severe class imbalance inherent in clinical data, we optimize this multi-label classification via Asymmetric Loss (ASL)
[
23
]
instead of standard BCE. Given the predicted probability
P
c
=
σ
⁡
(
p
c
)
P_{c}=\sigma(p_{c})
, the logic-set supervision loss is:
ℒ
l
​
o
​
g
​
i
​
c
=
1
C
​
∑
c
=
1
C
[
y
c
​
ℓ
1
​
(
P
c
)
+
(
1
−
y
c
)
​
ℓ
0
​
(
P
c
)
]
\mathcal{L}_{logic}=\frac{1}{C}\sum_{c=1}^{C}\left[y_{c}\,\ell_{1}(P_{c})+(1-y_{c})\,\ell_{0}(P_{c})\right]
(4)
where
ℓ
1
​
(
P
c
)
=
−
(
1
−
P
c
)
λ
1
​
log
⁡
(
P
c
)
\ell_{1}(P_{c})=-(1-P_{c})^{\lambda_{1}}\log(P_{c})
and
ℓ
0
​
(
P
c
)
=
−
P
c
λ
0
​
log
⁡
(
1
−
P
c
)
\ell_{0}(P_{c})=-P_{c}^{\lambda_{0}}\log(1-P_{c})
. Here,
y
c
∈
{
0
,
1
}
y_{c}\in\{0,1\}
is the ground truth from
𝒴
\mathcal{Y}
, and
λ
1
,
λ
0
\lambda_{1},\lambda_{0}
are the focusing parameters.
Finally, to synchronize the visual and text-guided pathways, a consistency constraint aligns
𝐳
\mathbf{z}
with the global report-conditioned representation
𝐡
0
\mathbf{h}_{0}
(derived by feeding the global report embedding
𝐭
0
\mathbf{t}_{0}
into the TCA module):
ℒ
c
​
o
​
n
​
s
=
1
−
𝐳
⊤
​
𝐡
0
‖
𝐳
‖
​
‖
𝐡
0
‖
\mathcal{L}_{cons}=1-\frac{\mathbf{z}^{\top}\mathbf{h}_{0}}{\|\mathbf{z}\|\|\mathbf{h}_{0}\|}
(5)
2.4
Uncertainty-Aware Refinement (UAR)
To rectify ambiguous MIL predictions during inference, we propose UAR to dynamically leverage the fine-grained semantic grounding of the TCA branch.
For a specific class
c
c
, let
P
c
=
σ
⁡
(
p
c
)
∈
[
0
,
1
]
P_{c}=\sigma(p_{c})\in[0,1]
denote the predicted probability from the MIL branch. We define an uncertainty score
u
c
u_{c}
:
u
c
=
1
−
|
2
​
P
c
−
1
|
α
u_{c}=1-|2P_{c}-1|^{\alpha}
(6)
where
α
≥
1
\alpha\geq 1
controls sensitivity, peaking (
u
c
→
1
u_{c}\to 1
) when the prediction is highly ambiguous (
P
c
≈
0.5
P_{c}\approx 0.5
).
To compute the complementary semantic score, we insert the disease label into the prompt
"This CT study shows:
{
disease
}
."
to extract the text embedding
𝐭
c
\mathbf{t}_{c}
. Using
𝐭
c
\mathbf{t}_{c}
as a query in the TCA module, we retrieve the pathology-specific visual representation
𝐡
c
\mathbf{h}_{c}
. The probability-aligned semantic score is then computed as
S
text
(
c
)
=
σ
⁡
(
cos
​
(
𝐡
c
,
𝐭
c
)
/
τ
)
S_{\text{text}}^{(c)}=\sigma(\text{cos}(\mathbf{h}_{c},\mathbf{t}_{c})/\tau)
. Finally, the refined prediction dynamically fuses both branches via an adaptive convex combination:
P
refined
(
c
)
=
(
1
−
λ
⋅
u
c
)
​
P
c
+
(
λ
⋅
u
c
)
​
S
text
(
c
)
P_{\text{refined}}^{(c)}=(1-\lambda\cdot u_{c})P_{c}+(\lambda\cdot u_{c})S_{\text{text}}^{(c)}
(7)
where
λ
∈
[
0
,
1
]
\lambda\in[0,1]
is a scaling factor. This dynamic formulation ensures that the text-alignment branch is exclusively engaged to rectify predictions when the visual discriminative logic remains inconclusive.
