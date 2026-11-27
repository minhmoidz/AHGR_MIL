# Mixture of Mini Experts: Overcoming the Linear Layer Bottleneck in Multiple Instance Learning

paper_id: dblp:journals/corr/abs-2603-22198
tier: H
source_used: html_arxiv
warning: none

## Intro

The technical advancements in computational pathology (CPath) have significantly transformed analysis of whole-slide images (WSIs), enabling machine learning models to achieve pathologist-level precision in diverse clinical tasks
(
Song et al., 2023
;
Bejnordi et al., 2017
;
Campanella et al., 2019
;
Bulten et al., 2022
)
.
However, unique challenges arise when analyzing gigapixel WSIs due to their immense size and morphological heterogeneity that spans diverse tissue structures, cellular formations, and spatially distributed pathological characteristics
(
Saltz et al., 2018
;
Abdul Jabbar et al., 2020
;
Marusyk & Polyak, 2010
)
. In this context, multiple instance learning (MIL) frameworks have emerged as the cornerstone approach to distill gigapixel images into condensed slide-level representations for accurate downstream performance
(
Chen et al., 2024b
;
Lu et al., 2021
;
Shao et al., 2021
;
Wagner et al., 2023
;
Li et al., 2021
)
.
The MIL framework consists of three stages: 1) Dividing a WSI into a set of smaller image patches, which are encoded into general-purpose features with a patch feature encoder, 2) transforming the
general-purpose
features into
task-specific
features with a linear layer, and 3) aggregating the feature set into a slide-level representation. The first and last stages have been studied substantially, through histopathology foundation models that produce features encompassing diverse histomorphological concepts
(
Wang et al., 2022
;
Xu et al., 2024
;
Chen et al., 2024a
;
Wang et al., 2024
;
Lu et al., 2024
)
and aggregation architectures that yield task-optimized slide representations
(
Ilse et al., 2018
;
Lu et al., 2021
;
Shao et al., 2021
;
Campanella et al., 2024
)
.
However, the critical intermediate step of encoding task-specific patch features remains unexplored. Most MIL models obtain task-specific representation by applying the same linear layer to all patch embeddings, regardless of their morphological content. We hypothesize that applying a single transformation to all patches limits the model’s ability to capture diverse morphological features, ultimately reducing the quality of slide-level predictions. In breast cancer lesion subtyping, for example, diverse concepts such as epithelial cell morphology, spatial arrangement, and stromal layer architectures are collectively important factors for diagnosis
(
Brancati et al., 2021
)
. This diversity suggests that the task-specific transformation would ideally separate patch embeddings into clusters corresponding to distinct morphological concepts; while in practice, the output of the linear layer forms a relatively continuous embedding space (
Fig.
1
A
). As a result, MIL aggregation may struggle to distinguish between the array of morphological concepts necessary for a comprehensive slide-level representation.
Figure 1:
The plug-and-play MoE module for MIL.
Mammoth
replaces the task-specific linear layer in MIL models with a mixture of experts.
(
a
)
Mammoth
leads to a structured embedding space (each expert corresponds to a different color) in contrast to the original linear layer and (
b
) results in improved slide-level classification performance, regardless of MIL model.
These insights warrant a more flexible architecture that can adapt its transformations based on the morphological content of each patch. Mixture of experts
(
Jacobs et al., 1991
;
Jordan & Jacobs, 1994
;
Eigen et al., 2013
)
(MoE) presents a promising solution by maintaining a collection of specialized linear layers, known as
experts
, each optimized to process a different morphological pattern. A dynamic routing mechanism directs each patch to the most appropriate expert, enabling more nuanced feature transformations than those of a single linear layer
(
Eigen et al., 2013
;
Shazeer et al., 2017
;
Cai et al., 2024
)
.
However, a critical challenge of MoE is training instability: the hard assignments of experts to inputs lead to poor gradient flow, leading to imbalanced expert utilization, with certain experts receiving most inputs
(
Cai et al., 2024
)
. Learning an effective hard assignment is particularly challenging in CPath due to the massive number of patch features (
≈
10,000
\approx 10,000
per sample) and the small number of training samples (
<
1,000
<1,000
patients) compared to traditional MoE tasks. MIL models also frequently suffer from poor generalizability: adding more experts can exacerbate these problems, increasing the risk of overfitting due to the expanded parameter count
(
Shao et al., 2025
)
.
To address these challenges, we propose
Mammoth
, a MoE module that replaces the task-specific linear layer for learning specialized patch feature transformations.
Mammoth
is a plug-and-play module that can be integrated into any MIL model to improve downstream performance (
Fig.
1
B.
), operating with the same parameter budget as the linear layer.
Instead of hard expert assignments that lead to training instability,
Mammoth
leverages soft expert assignment where each expert processes a different linear combination of all patch embeddings, improving gradient flow and expert utilization
(
Puigcerver et al., 2024
;
Liu et al., 2024
)
. Building on this foundation,
Mammoth
introduces several model designs uniquely suited to addressing the challenges of CPath slide classification. First, we partition each patch embedding into multiple embedding heads, with each smaller embedding processed in parallel by different MoE heads. This multihead approach not only provides fine-grained control over the patch embedding subspace but also handles larger patch embedding size (
>
>
1,024) compared to that of typical input token in natural images (
196
196
or
256
256
). Next, we employ low-rank decomposition in expert layers and weight sharing for parameter efficiency, enabling
Mammoth
to replace the original linear layer without altering the model size. Finally,
Mammoth
produces a compact set of output embeddings from the large input patch embedding set (
>
25
×
>25\times
reduction). This distills the large, noisy input set to a compact set of representative morphological aggregates, akin to prototype-based aggregation
(
Vu et al., 2023
;
Song et al., 2024a
;
Song et al., 2024b
)
.
Our work demonstrates that applying multiple small, specialized transformations to each patch embedding via
Mammoth
substantially outperforms the conventional approach of using a single, larger transformation for all patch embeddings (
Fig.
1
B
). Our key contributions are as follows:
•
We propose
Mammoth
, a general-purpose MoE layer designed for gigapixel WSI classification that can be easily integrated into any MIL framework.
•
We identify the task-specific linear layer as a critical performance bottleneck, showing that
Mammoth
improves performance in 130 out of the 152 examined configurations and allows simple MIL methods to outperform sophisticated MIL methods at baseline.
•
Interpretability analyses confirm that
Mammoth
experts learn to specialize in distinct morphological concepts.
•
Extensive ablations reveal that
Mammoth
surpasses other MoE adaptations in CPath.

## Method

We present
Mammoth
, a
MA
trix-factorized
M
ixture
M
odule of
T
ransformation Heads for learning task-specific WSI patch representations in CPath.
Mammoth
can easily replace the standard linear layer of any MIL architecture with a mixture of small, specialized multi-head experts, leading to improved downstream performance with the same parameter count (
Fig.
2
).
Figure 2:
Mammoth
architecture
Mammoth
replaces the initial linear layer of MIL models, transforming generic patch features into task-optimized features with a multiheaded soft MoE. Patch features are routed to different combinations of slots and experts for task- and morphology-specific processing.
The MoE outputs are concatenated and fed into the MIL model.
To obtain a set of embeddings for MIL, each WSI is divided into
256
×
256
256\times 256
pixel patches, each of which is encoded into an embedding (
≈
\approx
1,024 dim) by a pretrained histopathology patch feature encoder
(
Campanella et al., 2024
)
. This results in a set of patch embeddings
𝐗
=
{
𝐱
i
}
i
=
1
N
\mathbf{X}=\{\mathbf{x}_{i}\}_{i=1}^{N}
,
𝐱
i
∈
ℝ
D
\mathbf{x}_{i}\in\mathbb{R}^{D}
for
N
N
patches of a given WSI (
N
≈
10,000
N\approx 10,000
). A standard MIL framework,
f
MIL
​
(
⋅
)
f_{\operatorname{MIL}}(\cdot)
, which converts
𝐗
\mathbf{X}
into the slide-level embedding
𝐱
WSI
∈
ℝ
D
′
\mathbf{x}_{\text{WSI}}\in\mathbb{R}^{D^{\prime}}
, can be decomposed into the aggregator
f
MIL
agg.
f_{\operatorname{MIL}}^{\text{agg.}}
and the linear layer
f
MIL
linear
f_{\operatorname{MIL}}^{\text{linear}}
,
𝐱
WSI
=
f
MIL
​
(
{
𝐱
i
}
i
=
1
N
)
=
f
MIL
agg.
​
(
{
f
MIL
linear
​
(
𝐱
i
)
}
i
=
1
N
)
.
\mathbf{x}_{\text{WSI}}=f_{\operatorname{MIL}}\left(\{\mathbf{x}_{i}\}_{i=1}^{N}\right)=f_{\operatorname{MIL}}^{\text{agg.}}\left(\{f_{\operatorname{MIL}}^{\text{linear}}(\mathbf{x}_{i})\}_{i=1}^{N}\right).
(1)
Mammoth
replaces
f
MIL
linear
​
(
⋅
)
f_{\operatorname{MIL}}^{\text{linear}}(\cdot)
with following operations: (1) input partitioning into multiple segments (
Section
3.1
), (2) a slot-based pooling module based on a set of patch prototypes (
Section
3.2
), (3) a low-rank projection with matrix factorization (
Section
3.3
), and (4) concatenation of processed partitions to form output (
Section
3.4
).
3.1
Multi-head processing of input embeddings
To enhance the expressivity of the input patch embeddings, we employ multi-head processing, where each head accounts for a different partition of the embedding. Specifically, each head consists of a MoE architecture comprised of
E
E
experts, each with
S
S
slots.
After applying linear layer
𝐖
∈
ℝ
(
P
⋅
H
)
×
D
\mathbf{W}\in\mathbb{R}^{(P\cdot H)\times D}
to reduce the size of the embedding, it is divided into
H
H
non-overlapping partitions, with the
h
th
h^{\text{th}}
head processing the
h
th
h^{\text{th}}
partition. The
h
th
h^{\text{th}}
partition
𝐱
¯
i
,
h
\mathbf{\bar{x}}_{i,h}
is given as
𝐱
¯
i
,
h
=
(
𝐖𝐱
i
)
[
(
h
−
1
)
P
+
1
:
h
P
]
∈
ℝ
P
.
\mathbf{\bar{x}}_{i,h}=(\mathbf{W}\mathbf{x}_{i})[(h-1)P+1:hP]\in\mathbb{R}^{P}.
(2)
Each set of partitioned embeddings
{
𝐱
¯
i
,
h
}
i
=
1
N
\{\mathbf{\bar{x}}_{i,h}\}_{i=1}^{N}
is independently processed by a distinct MoE, prior to the head-level concatenation at the last stage. For notational decluttering, we drop the subscript
h
h
for
Sections
3.2
and
3.3
, noting that the same operations are performed on all heads. This is different from Multihead MoE
(
Wu et al., 2024a
)
, which flattens the partitioned embeddings into a larger set of
N
⋅
H
N\cdot H
embeddings and processes them with a shared pool of experts.
3.2
Slot-based pooling
We apply slot-based pooling to obtain linear combinations of
{
𝐱
¯
i
}
i
=
1
N
\{\mathbf{\bar{x}}_{i}\}_{i=1}^{N}
, with each slot representing a unique morphological concept. For a given expert
k
k
, we pool the embeddings
{
𝐱
¯
i
}
i
=
1
N
\{\mathbf{\bar{x}}_{i}\}_{i=1}^{N}
to
S
S
slots via weighted averaging, based on the similarity of each input embedding to slot-specific trainable and randomly initialized prototypes
{
𝐬
j
(
k
)
}
j
=
1
S
\{\mathbf{s}_{j}^{(k)}\}_{j=1}^{S}
with
𝐬
j
(
k
)
∈
ℝ
P
\mathbf{s}_{j}^{(k)}\in\mathbb{R}^{P}
.
The similarity score of an input embedding with each prototype is computed with the inner product, normalized with a softmax operation across
N
N
embeddings. The score
α
j
,
i
(
k
)
\alpha_{j,i}^{(k)}
represents the similarity of the
i
th
i^{\text{th}}
embedding to slot
j
j
of expert
k
k
, and is used to compute the slot embedding
𝐮
j
(
k
)
∈
ℝ
P
\mathbf{u}_{j}^{(k)}\in\mathbb{R}^{P}
,
α
j
,
i
(
k
)
=
exp
⁡
(
⟨
𝐱
¯
i
,
𝐬
j
(
k
)
⟩
)
∑
i
′
=
1
N
exp
⁡
(
⟨
𝐱
¯
i
′
,
𝐬
j
(
k
)
⟩
)
,
𝐮
j
(
k
)
=
∑
i
=
1
N
α
j
,
i
(
k
)
⋅
𝐱
¯
i
,
\alpha_{j,i}^{(k)}=\frac{\exp(\langle\mathbf{\bar{x}}_{i},\mathbf{s}_{j}^{(k)}\rangle)}{\sum_{i^{\prime}=1}^{N}\exp(\langle\mathbf{\bar{x}}_{i^{\prime}},\mathbf{s}_{j}^{(k)}\rangle)},\quad\mathbf{u}_{j}^{(k)}=\sum_{i=1}^{N}\alpha_{j,i}^{(k)}\cdot\mathbf{\bar{x}}_{i},
(3)
where
⟨
⋅
,
⋅
⟩
\langle\cdot,\cdot\rangle
denotes the inner product and
𝐮
j
(
k
)
\mathbf{u}_{j}^{(k)}
is computed as the average of input embeddings weighted by the similarity scores. The non-zero score
α
j
,
i
(
k
)
\alpha_{j,i}^{(k)}
forms the basis of soft expert assignment, by allowing all patch embeddings to contribute to every slot and consequently to every expert.
In this context, each weighted average can be interpreted as a summary of a distinct histomorphological feature in the WSI, as demonstrated in
Figures
3
and
A3
-
A7
.
3.3
Low-rank experts
With each slot aggregating a distinct morphological concept, we introduce experts to perform feature transformations tailored to each slot. For each expert, MoE typically uses an MLP to process the slot embedding,
𝐳
j
(
k
)
=
LayerNorm
⁡
(
ReLU
⁡
(
𝐖
full
(
k
)
​
𝐮
j
(
k
)
)
)
\mathbf{z}_{j}^{(k)}=\operatorname{LayerNorm}(\operatorname{ReLU}(\mathbf{W}^{(k)}_{\text{full}}\mathbf{u}_{j}^{(k)}))
,
where
𝐖
full
(
k
)
∈
ℝ
(
D
′
/
H
)
×
P
\mathbf{W}^{(k)}_{\text{full}}\in\mathbb{R}^{(D^{\prime}/H)\times P}
represent the linear transformations and the ReLU and layer normalization represent additional nonlinearity.
The dense matrix
𝐖
full
(
k
)
\mathbf{W}^{(k)}_{\text{full}}
, however, presents a scaling challenge as the parameter count increases proportionally with the number of experts. To alleviate this undesirable scaling property, we approximate
𝐖
full
(
k
)
\mathbf{W}_{\text{full}}^{(k)}
as a composition of light-weight expert-specific
𝐖
low
(
k
)
∈
ℝ
(
D
′
/
H
)
×
Q
\mathbf{W}_{\text{low}}^{(k)}\in\mathbb{R}^{(D^{\prime}/H)\times Q}
and shared
Φ
∈
ℝ
Q
×
P
\Phi\in\mathbb{R}^{Q\times P}
weight matrices. The low-rank expert output,
𝐳
j
(
k
)
∈
ℝ
D
′
/
H
\mathbf{z}_{j}^{(k)}\in\mathbb{R}^{D^{\prime}/H}
, is given as
𝐳
j
(
k
)
=
LayerNorm
⁡
(
ReLU
⁡
(
𝐖
low
(
k
)
⋅
Φ
​
𝐮
j
(
k
)
)
)
.
\begin{split}\mathbf{z}_{j}^{(k)}&=\operatorname{LayerNorm}(\operatorname{ReLU}(\mathbf{W}^{(k)}_{\text{low}}\cdot\Phi\mathbf{u}_{j}^{(k)})).\end{split}
(4)
Such low-rank decomposition
(
Hu et al., 2021
;
Handschutter et al., 2020
)
,
𝐖
full
(
k
)
≃
𝐖
low
(
k
)
⋅
Φ
\mathbf{W}^{(k)}_{\text{full}}\simeq\mathbf{W}_{\text{low}}^{(k)}\cdot\Phi
, allows us to scale the number of experts while maintaining a fixed parameter budget.
3.4
Mammoth
output for downstream tasks
The low-rank expert output
𝐳
j
,
h
(
k
)
\mathbf{z}_{j,h}^{(k)}
, corresponding to head
h
h
, is concatenated across all heads to form the final
Mammoth
output,
𝐳
j
(
k
)
=
Concat
⁡
(
[
𝐳
j
,
1
(
k
)
,
…
,
𝐳
j
,
H
(
k
)
]
)
∈
ℝ
D
′
\mathbf{z}_{j}^{(k)}=\operatorname{Concat}([\mathbf{z}_{j,1}^{(k)},\ldots,\mathbf{z}_{j,H}^{(k)}])\in\mathbb{R}^{D^{\prime}}
. Consequently, the output set
{
𝐳
j
(
k
)
}
j
,
k
=
1
S
⋅
E
\{\mathbf{z}_{j}^{(k)}\}_{j,k=1}^{S\cdot E}
, instead of the original embedding set
{
𝐱
i
}
i
=
1
N
\{\mathbf{x}_{i}\}_{i=1}^{N}
, is processed by
f
MIL
agg.
f_{\operatorname{MIL}}^{\text{agg.}}
.
This differs from Soft MoE
(
Puigcerver et al., 2024
)
which returns the updated patch embeddings
{
𝐱
^
i
}
i
=
1
N
\{\hat{\mathbf{x}}_{i}\}_{i=1}^{N}
of the same set size as the input, computed as a linear combination of
{
𝐳
j
(
k
)
}
j
,
k
=
1
S
⋅
E
\{\mathbf{z}_{j}^{(k)}\}_{j,k=1}^{S\cdot E}
. In contrast,
Mammoth
condenses morphological information into a smaller set of
S
⋅
E
≪
N
S\cdot E\ll N
task-specific embeddings. This reduced number of input embeddings for
f
MIL
agg.
f_{\operatorname{MIL}}^{\text{agg.}}
facilitates stable model training by simplifying the aggregation step, similar to prototype-based approaches
(
Vu et al., 2023
;
Song et al., 2024a
;
Song et al., 2024b
)
.
