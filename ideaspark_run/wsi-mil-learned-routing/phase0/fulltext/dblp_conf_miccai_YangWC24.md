# MambaMIL: Enhancing Long Sequence Modeling with Sequence Reordering in Computational Pathology

paper_id: dblp:conf/miccai/YangWC24
tier: H
source_used: html_arxiv
warning: none

## Intro

†
†
†
means the equal contribution.
∗
means the corresponding author.
The digitalization of pathological images into Whole Slide Images (WSIs) has paved the way for computer-aided analysis in computational pathology. However, employing deep learning methods for WSI analysis encounters unique challenges, primarily due to the high resolution of WSIs and the lack of pixel-level annotations. To address these issues, Multiple Instance Learning (MIL)
[
1
,
2
]
has arisen as an ideal solution, where each WSI is represented as a “bag” and partitioned into a sequence of tissue patches termed “instances”. With at least one instance being positive, the bag is classified as positive, otherwise negative.
The most widely used paradigm of MIL involves converting instances into low-dimensional features using pre-trained models
[
3
,
4
,
5
]
, followed by aggregating these features into bag-level representations for subsequent analysis.
Under this paradigm, MIL conceptualizes WSI analysis as a long sequence modeling problem, aiming to model the correlation between instances as well as overall contextual information within the entire bag to capture discriminative information.
Despite the impressive performance, there remain several issues in existing MIL methods. Attention-based methods
[
6
,
7
,
8
,
9
]
primarily focus on instance-level information based on independent and identical distribution hypotheses. However, these methods neglect the contextual relationships among instances, resulting in inadequate representations of WSIs. Additionally, several methods
[
10
,
11
,
12
]
utilize Transformer
[
13
]
for its capability to explore mutual-correlations between instances and model long sequences. Nonetheless, they face significant performance bottlenecks due to extensive computations and overfitting. Overall, the existing methods have limitations in comprehensively mining the contextual information within long sequences, which hinders their performance.
Recently, Structured State Space Sequence (S4)
[
14
]
has been introduced as an efficient and effective architecture to address the bottleneck concerning long sequence modeling. Furthermore, Selective Scan Space State Sequential Model
[
15
]
, namely Mamba, advances S4 in discrete data modeling by employing an input-dependent selection mechanism and a hardware-aware algorithm, which enables Mamba to achieve linear complexity without sacrificing global receptive fields. However, for inherently non-sequential visual data, the direct application of Mamba to a patchified and flattened image would inevitably lead to a constraint in the receptive fields. This limitation stems from the fact that Mamba solely permits interactions between each patch and previously scanned positions, precluding the estimation of relationships with unscanned patches. Unlike typical visual modalities, WSIs contain scattered and scarce positive patches that exhibit weak spatial correlation, which makes them highly suitable for leveraging the robust sequential modeling capabilities of Mamba. Recently, S4MIL
[
16
]
introduces S4 model to WSI analysis as a multiple instance learner for instance sequences, which demonstrates the effectiveness of SSM in capturing long-range dependencies. Note that it directly adopts the S4 model without fully considering the unique characteristics of WSIs, resulting in sub-optimal results.
Motivated by the above observations, we propose an efficient and effective benchmark MIL model (MambaMIL) with the following contributions: (1) We incorporate the Mamba framework in MIL to tackle the challenges associated with long sequence modeling and overfitting, marking the first application of Mamba in computational pathology. (2) We propose the Sequence Reordering Mamba (SR-Mamba) aware of the order and distribution of instances, which excels at capturing long-range dependencies among scattered positive instances. As the core component of MambaMIL, SR-Mamba is tailored to learn the correlations between instances in both sequential ordering and transpositional ordering, which significantly enhances the capability of the original Mamba to capture more discriminative features. (3) To investigate the effectiveness of MambaMIL, we conduct comprehensive experiments including overall comparison and ablation studies on two challenging tasks across nine datasets, which demonstrates that MambaMIL can achieve superior performance against the state-of-the-art.

## Method

In this section, we start by presenting the preliminaries associated with State Space Models. Subsequently, we elaborate on the MambaMIL and its core component: Sequence Reordering Mamba (SR-Mamba).
2.1
Preliminaries
Inspired by State Space Models
[
17
]
, structured state space sequence (S4) models have emerged as a promising architecture for effective long sequence modeling. S4 models are defined with four parameters
(
△
,
A
,
B
,
C
)
(\bigtriangleup,A,B,C)
as linear time-invariant systems, which map stimulation
x
⁡
(
t
)
∈
ℝ
L
x(t)\in\mathbb{R}^{L}
to response
y
⁡
(
t
)
∈
ℝ
L
y(t)\in\mathbb{R}^{L}
though an implicit latent state
h
⁡
(
t
)
∈
ℝ
N
h(t)\in\mathbb{R}^{N}
. The entire progress can be formulated as,
h
′
​
(
t
)
=
A
​
h
​
(
t
)
+
B
​
x
​
(
t
)
,
y
⁡
(
t
)
=
C
​
h
​
(
t
)
,
h^{\prime}(t)=Ah(t)+Bx(t),~~y(t)=Ch(t),
(1)
where
A
∈
ℝ
N
×
N
A\in\mathbb{R}^{N\times N}
refers to evolution parameter.
B
∈
ℝ
N
×
1
B\in\mathbb{R}^{N\times 1}
and
C
∈
ℝ
N
×
1
C\in\mathbb{R}^{N\times 1}
present projection parameters. S4 models utilize a timescale parameter
△
\bigtriangleup
to transform the continuous parameters
A
A
,
B
B
to the discrete parameters
A
¯
\bar{A}
,
B
¯
\bar{B}
,
A
¯
=
exp
(
△
A
)
,
B
¯
=
(
△
A
)
−
1
(
exp
(
△
A
)
−
I
)
⋅
△
B
.
\bar{A}=\exp(\bigtriangleup A),~~\bar{B}=(\bigtriangleup A)^{-1}(\exp(\bigtriangleup A)-I)\cdot\bigtriangleup B.
(2)
After transforming the parameters, we can utilize the discrete parameters to re-frame the Eq.
1
in the recurrent mode for efficient autoregressive inference,
h
t
=
A
¯
​
h
t
−
1
+
B
¯
​
x
t
,
y
t
=
C
​
h
t
.
h_{t}=\bar{A}h_{t-1}+\bar{B}x_{t},~~y_{t}=Ch_{t}.
(3)
Alternatively, the models can also compute output through convolutional mode for efficient parallelizable training,
K
¯
=
(
C
​
B
¯
,
C
​
A
​
B
¯
,
…
,
C
​
A
¯
M
−
1
​
B
¯
)
,
y
=
x
∗
K
¯
.
\bar{K}=(C\bar{B},C\bar{AB},...,C\bar{A}^{M-1}\bar{B}),~~y=x*\bar{K}.
(4)
Mamba further integrates selection mechanisms into S4 models to make the parameters be functions of the input with the efficient hardware-aware parallel algorithm.
Therefore, Mamba can conduct effective and efficient long sequence modeling by selectively propagating or forgetting information along the sequence based on the current token.
Figure 1:
Overview of MambaMIL. Given a set of patches cropped from a slide, we sequentially utilize Feature Extractor, Linear Projection, stacked SR-Mamba modules and Aggregation for WSI analysis.
2.2
Overview of MambaMIL
To efficiently capture the comprehensive contextual information within long sequences of instances, we introduce a novel approach, MambaMIL, by integrating the Mamba framework into MIL, as illustrated in Fig.
1
. By inheriting the attributes of Mamba, MambaMIL enables each instance to interact with any of the previously scanned instances through a compressed hidden state, which facilitates effective modeling of long sequences while concurrently mitigating computational complexity.
Specifically, given a WSI, we partition the tissue
regions into a sequence of
L
L
patches
{
p
1
,
p
2
,
…
,
p
L
}
\{p_{1},p_{2},...,p_{L}\}
, followed by mapping all the patches into instance features
X
∈
ℝ
L
×
D
X\in\mathbb{R}^{L\times D}
by Feature Extractor, where
D
D
refers to the feature dimension. Subsequently, the input
X
X
is passed through Linear Projection to reduce the dimension. The output is then fed into a series of stacked SR-Mamba modules, which are responsible for modeling long sequences. Finally, we utilize the Aggregation module to obtain bag-level representations for downstream tasks.
2.3
Sequence Reordering Mamba
To tackle the restricted receptive fields, we devise the Sequence Reordering Mamba (SR-Mamba) aware of the order and distribution of instances, which exploits the inherent valuable information embedded within the instances. As illustrated in Fig.
1
, considering the scattered and scarce positive patches, we establish parallel SSM-based branches upon vanilla Mamba to enhance long sequence modeling. SR-Mamba models two long sequences with distinct sequence orderings, each associated with a unique compressed hidden state, facilitating the learning of more discriminative features.
In detail, given instance features
X
∈
ℝ
L
×
D
X\in\mathbb{R}^{L\times D}
, we first partition the sequence of instances into non-overlapping segments of size
R
R
, and obtain
N
=
L
/
R
N=L/R
segments from the entire sequence. For sequences whose lengths are not divisible by
R
R
, we pad them with zeros for subsequent reordering. Then the
X
X
is fed into two independent branches.
For the first branch, we preserve the original ordering of
X
X
, which is fed to the subsequent Casual Convolution Layer and State Space Model (SSM) for sequence modeling. The entire process can be formulated as:
X
′
=
Norm
⁡
(
X
)
,
Y
=
SSM
⁡
(
SiLU
⁡
(
Conv1D
⁡
(
Linear
⁡
(
X
′
)
)
)
CLOSE
.
X^{\prime}=\operatorname{Norm}(X),\quad Y=\operatorname{SSM}(\operatorname{SiLU}(\operatorname{Conv1D}(\operatorname{Linear}(X^{\prime}))).
(5)
Then the
X
X
is also used to generate the gating value for
Y
Y
obtained from SSM,
Z
=
SiLU
⁡
(
Linear
⁡
(
X
′
)
)
,
X
′′
=
Z
⊙
Y
.
Z=\operatorname{SiLU}(\operatorname{Linear}(X^{\prime})),\quad X^{\prime\prime}=Z\odot Y.
(6)
Figure 2:
Illustration of Sequence Reordering Operation.
For the second branch, we propose a Sequence Reordering operation as the core component of SR-Mamba. Specifically, the input instance features are reshaped into a 2-D feature map,
X
∈
ℝ
L
×
D
→
X
2
​
d
∈
ℝ
R
×
N
×
D
X\in\mathbb{R}^{L\times D}\xrightarrow{}X_{2d}\in\mathbb{R}^{R\times N\times D}
. We then sample instances from each non-overlapping segment successively along the second dimension of
X
2
​
d
X_{2d}
, which can be regarded as feature re-embedding. By performing this, we generate the instance features
X
r
X_{r}
with the new ordering, which can be utilized to embed more discriminative features by the inherent position-sensitive characteristic of Mamba.
The entire Sequence Reordering operation is depicted in Fig.
2
. Then we utilize the subsequent Casual Convolution Layer and State Space Model to model
X
r
X_{r}
,
X
r
′
=
Norm
⁡
(
X
r
′
)
,
Y
r
=
SSM
⁡
(
SiLU
⁡
(
Conv1D
⁡
(
Linear
⁡
(
X
r
′
)
)
)
CLOSE
.
X_{r}^{\prime}=\operatorname{Norm}(X_{r}^{\prime}),\quad Y_{r}=\operatorname{SSM}(\operatorname{SiLU}(\operatorname{Conv1D}(\operatorname{Linear}(X_{r}^{\prime}))).
(7)
For the enhanced
X
r
′
X_{r}^{\prime}
, we rearrange the sequence into original ordering through partitioning and permutation operations, and gate the instance features by
Z
Z
:
Y
r
′
=
ψ
⁡
(
Y
r
)
,
X
r
′′
=
Z
⊙
Y
r
′
,
Y_{r}^{\prime}=\psi(Y_{r}),\quad X_{r}^{\prime\prime}=Z\odot Y_{r}^{\prime},
(8)
where
ψ
\psi
denotes sequence restoration operation. After modeling the long sequences with distinct orderings, we can obtain two discriminative instance features
X
′′
X^{\prime\prime}
and
X
r
′′
X_{r}^{\prime\prime}
, and aggregate them to obtain
X
o
​
u
​
t
​
p
​
u
​
t
X_{output}
. We devise the aggregation operation as an element-wise addition of the two features,
X
output
=
Linear
⁡
(
X
′′
+
X
r
′′
)
+
X
.
X_{\text{output}}=\operatorname{Linear}(X^{\prime\prime}+X^{\prime\prime}_{r})+X.
(9)
Distinct from the original Mamba, we maintain the sequential ordering and distribution, while generating new ordering of the instances from a global perspective for feature re-embedding.
Building upon the vanilla Mamba, SR-Mamba is tailored to robustly comprehend and perceive lengthy sequences of instances that are partitioned from WSIs. Built on stacked SR-Mamba modules, MambaMIL is capable of modeling long-range dependencies with linear complexity, resulting in effective model generalization.
