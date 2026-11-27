# Rényi Attention Entropy for Patch Pruning

paper_id: semanticscholar:6e5d15491f05036d7c17dd72a75d2e0a9a2c6b54
tier: T2
source_used: html_arxiv
warning: none

## Intro

Deep neural networks, with their strong pattern recognition capabilities, have driven rapid progress across vision, language, and speech. In the field of computer vision, convolutional neural networks leverage local inductive biases from
convolution
, while Transformers
[
26
]
learn long-range dependencies directly from data via
self-attention
. These approaches have proved the effectiveness across a wide range of vision tasks.
In particular, the Vision Transformer (ViT)
[
9
]
is a promising direction and has emerged as a new paradigm. ViT divides an image into fixed-size patches, embeds them as tokens, and uses self-attention to directly handle long-range dependencies among patches. This framework has established ViT-based architecture as strong foundation models for image recognition
[
9
,
15
,
25
]
. However, the computational cost of self-attention scales quadratically with the number of patches, hence inference and training costs become expensive for high-resolution inputs and for tasks that require fine-grained discrimination. In spatiotemporal data, similarity between consecutive frames often produces redundant patches. To address these issues, patch pruning, which removes redundant patches that are unnecessary for solving a given task at an early stage in the network, has become key to building practical vision models.
Figure 1:
Overview of our key idea. The left figure shows an attention entropy map, where red indicates higher entropy and blue indicates lower entropy. We observe that low attention entropy corresponds to foreground regions and high attention entropy to background, which helps identify informative patches. Based on this, we use attention entropy as the pruning criterion, as illustrated on the right.
Estimating which patches to keep remains challenging. Existing pruning criteria mainly rely on summary statistics of attention magnitudes
[
14
,
13
,
11
,
10
]
, which do not directly quantify the model’s certainty or the concentration of attention across patches. For example, a patch can receive a high attention score even when attention is broadly dispersed across many locations, which weakens the evidence for retaining that patch. In addition, a large attention weight can coincide with a small contribution from the corresponding value vector
[
12
]
, in which case the patch should not be prioritized. Consequently, the magnitude-based importance of attention weights does not reliably distinguish uncertainty and can lead to over-retention of redundant patches or erroneous pruning of useful ones.
To resolve these issues, we propose an information-theoretic criterion for patch pruning. Specifically, we use the Shannon entropy
[
22
]
of the attention distribution and evaluate patch importance by its entropy. This quantity is often referred to as
attention entropy
. In NLP, attention entropy has been used to improve fairness and to mitigate bias by regularizing or auditing attention patterns
[
2
,
7
,
1
]
. It is also linked to Transformer training dynamics, where maintaining sufficient attention entropy stabilizes optimization and helps prevent attention collapse
[
31
]
. When self-attention is selective and concentrated on specific patches, the attention entropy is low. When self-attention is broadly spread across many patches, the attention entropy is high. Furthermore, as shown in Fig.
1
, using a DeiT-S
[
25
]
model pretrained on
ImageNet-1k
[
8
]
, we observe that low attention entropy tends to occur on foreground regions, whereas high attention entropy tends to occur on background regions. From this observation, we hypothesize that, especially in image classification, low-entropy patches correspond to object regions and are informative for prediction. We therefore design a pruning policy that preferentially keeps low-entropy patches and treats high-entropy patches, whose attention is dispersed across many locations, as candidates for removal.
Moreover, prior work suggests that attention entropy shapes how language models balance generality and specificity
[
27
,
7
]
. This motivates a criterion with tunable sensitivity to concentration, and we adopt Rényi entropy. Rényi entropy
[
21
]
is a generalization of Shannon entropy with an order parameter that controls peak emphasis. By adjusting this order, the score can accentuate sharp peaks and tune pruning strength to task characteristics. These entropy-based criteria require only a single forward pass, are easy to implement, need no additional training, and integrate cleanly with existing ViTs. We refer to our method as
Rényi Attention Entropy Pruning
.
In the experiments, we validated the effectiveness on both standard and fine-grained image classification. Especially, using a pre-trained DeiT-S and evaluating on
ImageNet-100
[
24
]
, our approach reduces computation by about 35% and improves inference speed by about 55% while limiting the accuracy drop to about 0.02 percentage points relative to no pruning. Under comparable computational cost, it achieved higher accuracy than prior patch pruning methods such as EViT
[
14
]
. In addition, adapting the pruning policy through the peak emphasis of Rényi entropy further improves the trade-off between accuracy and computation. In summary, our main contributions are as follows:
•
Information-theoretic patch pruning.
We introduce information-theoretic criteria, Shannon and Rényi attention entropies for patch pruning.
•
Rényi attention entropy.
Our Rényi attention entropy enables flexible control over peak emphasis and pruning strength, supporting task- and budget-aware policies.
•
Task-oriented pruning.
Comprehensive evaluations on
ImageNet-100
,
FGVC Aircraft
, and
Oxford Flowers102
demonstrated favorable accuracy-computation trade-offs and consistent gains from entropy-driven pruning.

## Method

In this section, we formulate our proposed attention entropy-based patch pruning strategy. First, we review the Vision Transformer model
[
9
]
in Section
3.1
and then define Shannon and Rényi attention entropies in Section
3.2
. Finally, we present our patch pruning framework utilizing these attention entropies as patch importance in Section
3.3
.
3.1
Vision Transformer
We formulate the Vision Transformer (ViT)
[
9
]
and its multi-head self-attention (MHSA). Given an input image, let the set of patch tokens be
{
𝒙
i
∈
ℝ
d
}
i
=
1
n
−
1
\{\boldsymbol{x}_{i}\in\mathbb{R}^{d}\}_{i=1}^{n-1}
and let
𝒙
class
∈
ℝ
d
\boldsymbol{x}_{\texttt{class}}\in\mathbb{R}^{d}
denote the
class
token. We collect them into
𝑿
=
[
𝒙
class
,
𝒙
1
,
…
,
𝒙
n
−
1
]
∈
ℝ
d
×
n
,
\displaystyle\boldsymbol{X}=\big[\boldsymbol{x}_{\texttt{class}},\,\boldsymbol{x}_{1},\dots,\boldsymbol{x}_{n-1}\big]\in\mathbb{R}^{d\times n},
(1)
This matrix is processed block by block, where each block consists of MHSA, a feed-forward network, and layer normalization
[
3
]
. The blocks model contextual relationships across the tokens corresponding to image patches.
MHSA carries out this modeling. Concretely, for a single attention head, using learnable Query and Key matrices
𝑾
Q
,
𝑾
K
∈
ℝ
d
×
d
′
\boldsymbol{W}_{Q},\boldsymbol{W}_{K}\in\mathbb{R}^{d\times d^{\prime}}
, we compute the attention weights
Attn
⁡
(
𝑿
)
:=
σ
⁡
(
𝑿
⊤
​
𝑾
K
​
𝑾
Q
⊤
​
𝑿
d
′
)
∈
ℝ
n
×
n
,
\displaystyle\mathrm{Attn}(\boldsymbol{X}):=\sigma\!\left(\frac{\boldsymbol{X}^{\top}\boldsymbol{W}_{K}\boldsymbol{W}_{Q}^{\top}\boldsymbol{X}}{\sqrt{d^{\prime}}}\right)\in\mathbb{R}^{n\times n},
(2)
where
σ
⁡
(
⋅
)
\sigma(\cdot)
denotes the softmax. Therefore, each row encodes the relation of a patch token
𝒙
i
\boldsymbol{x}_{i}
to all other tokens. In ViT, from this attention matrix and the token matrix obtained via a learnable Value matrix
𝑾
V
∈
ℝ
d
×
d
′
\boldsymbol{W}_{V}\in\mathbb{R}^{d\times d^{\prime}}
, the attended token matrix
𝑿
′
\boldsymbol{X}^{\prime}
is extracted as
𝑿
′
=
𝑾
V
⊤
​
𝑿
​
Attn
​
(
𝑿
)
∈
ℝ
d
′
×
n
.
\displaystyle\boldsymbol{X}^{\prime}=\boldsymbol{W}_{V}^{\top}\boldsymbol{X}\,\mathrm{Attn}(\boldsymbol{X})\in\mathbb{R}^{d^{\prime}\times n}.
(3)
In MHSA with
h
h
heads, we compute the above per head and then concatenate the head outputs followed by an output projection
𝑾
O
∈
ℝ
d
×
d
′
\boldsymbol{W}_{O}\in\mathbb{R}^{d\times d^{\prime}}
. With a residual connection, the token matrix propagated to the next block is
𝑿
¯
=
𝑿
+
[
Concat
heads
​
(
𝑾
O
​
𝑿
′
)
]
.
\displaystyle\bar{\boldsymbol{X}}=\boldsymbol{X}+\big[\mathrm{Concat}_{\text{heads}}(\boldsymbol{W}_{O}\boldsymbol{X}^{\prime})\big].
(4)
For simplicity, we omit layer normalization and the feed-forward sublayer in the equations. After
L
L
such blocks, the classification layer uses the final class token to produce class probabilities through a linear layer and a softmax function.
3.2
Attention Entropy as Patch Importance
We begin by formalizing the per-patch attention distribution that arises from the softmax in the attention computation (Eq. (
2
)) and then define attention entropies based on Shannon entropy
[
22
]
and Rényi entropy
[
21
]
.
First, the attention distribution is given by the following definition.
Definition 1
(Patch attention distribution)
Let
𝑿
p
​
a
​
t
​
c
​
h
​
e
​
s
=
[
𝒙
1
,
…
,
𝒙
n
−
1
]
∈
ℝ
d
×
(
n
−
1
)
\boldsymbol{X}_{patches}=\big[\boldsymbol{x}_{1},\dots,\boldsymbol{x}_{n-1}\big]\in\mathbb{R}^{d\times(n-1)}
be the matrix of patch tokens and
𝑾
Q
,
𝑾
K
∈
ℝ
d
×
d
′
\boldsymbol{W}_{Q},\boldsymbol{W}_{K}\in\mathbb{R}^{d\times d^{\prime}}
be learnable projection matrices. For the
i
i
-th patch
𝒙
i
\boldsymbol{x}_{i}
, its attention distribution over patch tokens
𝒂
⁡
(
𝒙
i
)
∈
ℝ
n
−
1
\boldsymbol{a}(\boldsymbol{x}_{i})\in\mathbb{R}^{n-1}
is
𝒂
⁡
(
𝒙
i
)
:=
σ
⁡
(
𝑿
p
​
a
​
t
​
c
​
h
​
e
​
s
⊤
​
𝑾
K
​
𝑾
Q
⊤
​
𝒙
i
d
′
)
,
\displaystyle\boldsymbol{a}(\boldsymbol{x}_{i}):=\sigma\!\left(\frac{\boldsymbol{X}_{patches}^{\top}\boldsymbol{W}_{K}\boldsymbol{W}_{Q}^{\top}\boldsymbol{x}_{i}}{\sqrt{d^{\prime}}}\right),
(5)
where
σ
⁡
(
⋅
)
\sigma(\cdot)
is the softmax function and
𝒂
⁡
(
𝒙
i
)
=
[
a
1
​
(
𝒙
i
)
,
…
,
a
n
−
1
​
(
𝒙
i
)
]
⊤
\boldsymbol{a}(\boldsymbol{x}_{i})=\big[a_{1}(\boldsymbol{x}_{i}),\ldots,a_{n-1}(\boldsymbol{x}_{i})\big]^{\top}
with
∑
j
=
1
n
−
1
a
j
​
(
𝒙
i
)
=
1
\sum_{j=1}^{n-1}a_{j}(\boldsymbol{x}_{i})=1
.
In practice this distribution is computed per head. Unless otherwise noted we aggregate head-wise quantities by a simple average for robustness across heads.
Figure 3:
Visualization of Rényi attention entropy (
α
=
2.0
\alpha=2.0
) for each Transformer block in DeiT-S. This visualization shows that attention entropy depends on Transformer layer depth, and lower entropy corresponds to foreground regions.
Given Definition
1
, we quantify the uncertainty of attention based on Shannon entropy
[
22
]
as follows.
Definition 2
(Shannon attention entropy)
The Shannon attention entropy of the
i
i
-th patch is
ℋ
(
𝒙
i
)
:=
−
∑
j
=
1
n
−
1
a
j
(
𝒙
i
)
log
a
j
(
𝒙
i
)
,
\displaystyle\mathcal{H}(\boldsymbol{x}_{i}):=-\sum_{j=1}^{n-1}a_{j}(\boldsymbol{x}_{i})\,\log a_{j}(\boldsymbol{x}_{i}),
(6)
where
log
\log
is the natural logarithm.
Shannon attention entropy attains its maximum for the uniform distribution and its minimum
0
0
when all mass concentrates on a single token. Hence higher values indicate attention dispersed over many tokens and lower values indicate attention concentrated on specific patches.
To control peak emphasis in a principled way we also consider a Rényi attention entropy, which is a generalization of Shannon attention entropy.
Definition 3
(Rényi attention entropy)
For order
α
>
0
\alpha>0
with
α
≠
1
\alpha\neq 1
, the Rényi attention entropy of the
i
i
-th patch is
ℋ
α
​
(
𝒙
i
)
:=
1
1
−
α
​
log
​
∑
j
=
1
n
−
1
a
j
​
(
𝒙
i
)
α
.
\displaystyle\mathcal{H}_{\alpha}(\boldsymbol{x}_{i}):=\frac{1}{1-\alpha}\,\log\sum_{j=1}^{n-1}a_{j}(\boldsymbol{x}_{i})^{\alpha}.
(7)
As the order approaches one,
ℋ
α
​
(
𝒙
i
)
\mathcal{H}_{\alpha}(\boldsymbol{x}_{i})
converges to the Shannon attention entropy. When
0
<
α
<
1
0<\alpha<1
lower-probability events receive relatively larger weight and dispersion is emphasized. When
α
>
1
\alpha>1
higher-probability events are emphasized and concentration is accentuated.
As a preliminary experiment, we visualize the attention entropy of each patch using a DeiT-S
[
25
]
model pretrained on
ImageNet-1k
[
8
]
. As shown in Fig.
3
, the visualizations reveal a clear trend: attention entropy is high in background regions and low in object regions. Therefore, we treat low-entropy patches as informative and retain them, while high-entropy patches are regarded as redundant candidates for pruning.
Table 1:
Top-1 accuracy(%) with DeiT-S on
ImageNet-100
(
IN-100
),
FGVC Aircraft
(
Aircraft
), and
Oxford Flowers102
(
Flowers
) under different keep rates
r
r
. The DeiT-S column reports scores without patch pruning. The bold scores indicate the best performance at each keep rate.
Configurations and baseline
Keep rate
r
r
Dataset
Method
DeiT-S
0.9
0.8
0.7
0.6
0.5
0.4
0.3
IN-100
EViT
86.74
86.06
86.04
86.46
85.68
85.32
84.50
83.92
Ours (Shannon)
86.74
86.40
85.74
86.14
85.66
85.54
84.70
84.16
Ours (Rényi,
α
=
2.0
\alpha=2.0
)
86.74
86.34
86.46
85.60
85.50
85.36
84.78
84.30
Ours (Rényi,
α
=
5.0
\alpha=5.0
)
86.74
85.88
86.20
86.30
85.78
85.44
85.18
84.00
Ours (Rényi,
α
=
10.0
\alpha=10.0
)
86.74
86.26
86.02
86.72
85.72
85.68
84.82
84.20
Aircraft
EViT
79.72
71.29
72.10
78.88
76.30
78.82
73.69
76.96
Ours (Shannon)
79.72
77.53
77.71
72.91
76.06
68.44
74.68
64.45
Ours (Rényi,
α
=
2.0
\alpha=2.0
)
79.72
71.56
67.54
77.11
71.50
73.87
80.02
70.15
Ours (Rényi,
α
=
5.0
\alpha=5.0
)
79.72
78.94
76.75
80.14
77.77
78.16
80.29
74.26
Ours (Rényi,
α
=
10.0
\alpha=10.0
)
79.72
79.84
74.32
78.55
78.70
80.29
77.38
77.08
Flowers
EViT
89.04
90.58
88.47
90.81
87.71
89.67
88.81
86.19
Ours (Shannon)
89.04
90.23
84.99
88.91
87.64
86.86
86.39
84.52
Ours (Rényi,
α
=
2.0
\alpha=2.0
)
89.04
89.64
88.26
90.63
88.49
88.76
87.04
83.61
Ours (Rényi,
α
=
5.0
\alpha=5.0
)
89.04
90.71
90.14
90.45
89.15
88.32
87.10
84.00
Ours (Rényi,
α
=
10.0
\alpha=10.0
)
89.04
88.37
90.11
89.75
87.93
87.97
86.21
67.26
3.3
Rényi Attention Entropy Pruning
Building on these observations, we propose patch pruning based on Shannon and Rényi attention entropies, as shown in Fig.
2
. We refer to our method as
Rényi Attention Entropy Pruning
. Following prior approaches
[
14
,
6
]
, our method applies the following patch pruning during the fine-tuning phase on the target dataset after building a pretrained model.
1.
Computing attention distribution and entropies.
The input sequence
𝑿
\boldsymbol{X}
is processed in each Transformer block. The softmax yields an attention distribution
𝒂
⁡
(
𝒙
i
)
\boldsymbol{a}(\boldsymbol{x}_{i})
for each patch and we quantify it using Shannon or Rényi attention entropy. In practice, we compute it per head and average across heads to obtain a per-layer score.
2.
Pruning policy based on importance.
Lower entropy indicates higher importance and such patches are retained, while higher entropy patches are treated as redundant candidates for pruning. We set a fixed keep ratio
k
k
before fine-tuning. Control tokens such as
class
are always retained. When using Rényi entropy, the peak emphasis is adjusted to match task characteristics and the compute budget.
3.
Layerwise pruning and propagation.
Only the selected tokens are propagated to the next layer, and the same procedure is repeated. Finally, prediction is made from the
class
token, achieving reduced computation while preserving accuracy.
