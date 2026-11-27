# FedWSIDD: Federated Whole Slide Image Classification via Dataset Distillation

paper_id: semanticscholar:a37b15380f9ecc3ea59f27ceb0ebcde02f96e323
tier: T2
source_used: html_arxiv
warning: none

## Intro

Computational pathology aims to enhance the precision of histopathological tissue examination and it is crucial for accurate disease diagnosis. Deep learning has demonstrated significant success in various digital pathology tasks; however, Whole Slide Images (WSIs) pose unique challenges. Their enormous size makes direct model training impractical, and the labour-intensive nature of annotation often limits available labels to the slide level.
To address these issues, weakly-supervised Multiple Instance Learning (MIL) frameworks
[
4
,
7
]
are commonly used, leveraging slide-level ground truth labels while treating each WSI as a collection of patches.
As with many machine learning applications, incorporating diverse data that reflect variations in patient populations and data collection protocols can significantly enhance MIL performance
[
20
]
. However, sharing medical data poses challenges, including regulatory and legal constraints, as well as technical obstacles like the high costs of data transfer and storage. Federated learning (FL) provides feasible solutions to the above issues by enabling algorithms to be trained on decentralised data across multiple institutions, allowing each institution to retain its data securely.
FL-based WSI classification methods have been actively developed in recent years
[
15
]
. Though effective, they focus on patch-level classification which requires precise patch-level annotations. However, such annotations are usually hard to obtain in real clinical scenarios. Thus, FedHisto
[
20
]
was proposed to tackle the more practical slide-level classification task where the MIL classifiers are shared between the centres and server. Huang
et al.
[
15
]
further enhanced the local model performance by introducing a dynamic parameter updating mechanism. However, these methods assume that centres have similar computational resources and identical MIL architectures, limiting their application in settings with heterogeneous MIL models.
Accordingly, we propose FedWSIDD, a novel federated learning (FL) algorithm for weakly supervised WSI classification that incorporates dataset distillation.
To ensure compatibility across different MIL models, rather than employing model augmentation
[
30
]
or maintaining a diverse MIL model pool
[
5
]
, we exploit the fact that pre-extracted features are MIL-agnostic. Hence, we explicitly design a dataset distillation
[
28
,
10
]
algorithm that matches the feature space between real and synthetic patches, enabling a more adaptable and efficient dataset distillation process.
Furthermore, to mitigate the training challenges caused by the inherent heterogeneity in the appearance of H&E-stained tissue slides, we integrate stain normalisation
[
9
,
8
,
22
]
into the dataset distillation process.
At each participating medical centre, dataset distillation is performed to generate synthetic slides, which are then transmitted to the central server. The server aggregates and redistributes these synthetic slides to all centres. Each centre subsequently incorporates the updated synthetic slides from other centres as local data augmentation in the next training round.
Our contributions can be summarised as follows:
•
We introduce FedWSIDD, a novel federated learning paradigm for weakly supervised WSI classification, where each centre learns and shares synthetic WSIs, enabling flexible MIL selection based on local computational resources.
•
We design a dataset distillation algorithm tailored for WSI datasets, which integrates stain normalisation into the learning process of synthetic patches, enhancing the quality of the synthetic slides and leading to enhanced downstream classification performance.
•
Extensive experiments demonstrate the effectiveness of FedWSIDD. Compared to state-of-the-art FL methods, FedWSIDD achieves superior performance across various settings, including both homogeneous and heterogeneous local models.

## Method

2.1
Preliminary
Figure 1:
FedWSIDD pipeline. Each client first generates a set of synthetic slides which are then transmitted to the server. The server gathers synthetic slides from all participating clients and distributes the aggregated synthetic slides to them. Upon receiving the synthetic slides, clients merge them with their original real slides for local training.
Given a WSI dataset consisting of
N
N
WSI slides
{
x
i
,
y
i
}
i
N
\{x_{i},y_{i}\}_{i}^{N}
, we first crop
x
i
x_{i}
into a set of patches
{
c
t
i
}
t
=
1
T
\{c_{t}^{i}\}_{t=1}^{T}
, where
T
T
could vary across WSIs. Then a pretrained feature extractor (
ℱ
\mathcal{F}
) is used to convert
c
t
i
c_{t}^{i}
to patch embedding
e
t
i
=
ℱ
⁡
(
c
t
i
)
e_{t}^{i}=\mathcal{F}(c_{t}^{i})
. This is usually done in an offline manner where
e
t
i
e_{t}^{i}
is then aggregated to form a bag representation that is handled by the MIL classifier (
G
{G}
) to obtain the slide-level prediction.
The standard Federated WSI classification involves multiple medical centres working collaboratively to enhance the performance of a global MIL model. In practical scenarios, different medical centres may have different computational resources and wish to adopt different feature extractors or MIL classifiers. Thus, we focus on the personalised federated WSI classification to tackle this heterogeneous local model scenario. Supposing we have
K
K
centres where each consists of their own WSI datasets (
{
D
1
,
D
2
,
⋯
,
D
K
}
\{D^{1},D^{2},\cdots,D^{K}\}
) and the task can be formulated as:
arg
⁡
min
{
G
k
}
k
=
1
K
⁡
ℒ
=
∑
k
=
1
K
|
D
k
|
|
D
|
​
𝔼
(
x
,
y
)
∈
D
k
​
ℒ
​
(
G
k
,
x
,
y
)
\mathop{\arg\min}_{\{{G}^{k}\}_{k=1}^{K}}\mathcal{L}=\sum_{k=1}^{K}\frac{|D^{k}|}{|D|}\mathbb{E}_{(x,y)\in D^{k}}\mathcal{L}({G}^{k};x,y)
(1)
here
D
D
represents the combined dataset from all centres,
G
k
{G}^{k}
denotes the MIL classifier selected by centre
k
k
and
ℒ
\mathcal{L}
is a task-specific loss function, and different MIL methods define
ℒ
\mathcal{L}
in various forms. For example, in CLAM
[
21
]
,
ℒ
\mathcal{L}
comprises both slide-level and patch-level loss components.
If all centres choose to use the same MIL classifier, this scenario becomes a homogeneous local model setup and standard FL methods can be applied.
2.2
Federated WSI Learning with Synthetic Slides
We illustrate the pipeline of FedWSIDD in Fig.
1
. Since each centre may have different computational resources and employ a distinct MIL classifier
G
k
G^{k}
, transmitting model weights or gradients, as done in traditional FL methods
[
20
]
, is neither practical nor efficient. To overcome this limitation, we propose generating a set of synthetic slides and transmitting
{
s
i
}
i
=
1
M
\{s_{i}\}^{M}_{i=1}
, where
M
M
represents the number of synthetic slides per class and satisfies
M
≪
N
M\ll N
, instead of exchanging model weights.
Specifically, each participating centre
k
k
first performs local synthetic slide generation using dataset distillation (see Sec.
2.3
for details) to produce
M
M
synthetic slides, denoted as
{
s
i
k
}
i
=
1
M
\{s^{k}_{i}\}^{M}_{i=1}
. These synthetic slides are then uploaded to the server, where the global synthetic slides (
S
S
) are aggregated as:
S
=
∪
k
∈
K
{
s
i
k
}
i
=
1
M
S=\mathop{\cup}_{k\in K}\{s_{i}^{k}\}_{i=1}^{M}
(2)
The global synthetic slides
S
S
are subsequently distributed back to the participating centres, where they are merged with real local slides for local MIL training.
2.3
Local Synthetic Slides with Dataset Distillation
Generating synthetic WSIs directly from real slides is highly challenging due to their gigapixel resolution. To address this, we represent each synthetic slide
s
i
s_{i}
as a collection of synthetic patches,
i.e.,
s
i
=
{
p
j
}
j
=
1
B
s_{i}=\{p_{j}\}_{j=1}^{B}
, where
p
j
∈
ℝ
C
×
H
×
W
p_{j}\in\mathbb{R}^{C\times H\times W}
and
B
≪
T
B\ll T
, with each patch treated as a set of learnable parameters.
To ensure compatibility across different MIL models, we leverage the fact that pre-extracted features are ML-agnostic. Thus, we explicitly match the feature space between real and synthetic patches, enabling a more adaptable and efficient dataset distillation process.
Specifically, during each distillation iteration, we iterate through all classes. For each class, we randomly sample one real slide (
x
j
x_{j}
) and one synthetic slide (
s
j
s_{j}
).
To mitigate training difficulties caused by the heterogeneity of H&E-stained tissue slides, we incorporate stain normalisation
[
22
]
into the training process. We apply stain normalisation
[
10
]
to both the real patches
{
c
t
j
}
t
=
1
T
\{c_{t}^{j}\}_{t=1}^{T}
within
x
j
x_{j}
and the synthetic patches
{
p
b
j
}
b
=
1
B
\{p_{b}^{j}\}_{b=1}^{B}
within
s
j
s_{j}
and perform feature matching using:
arg
⁡
min
{
p
b
j
}
b
=
1
B
⁡
ℒ
F
​
M
=
[
‖
1
T
​
∑
i
=
0
T
ℱ
⁡
(
c
t
j
)
−
1
B
​
∑
b
=
0
B
ℱ
⁡
(
p
b
j
)
‖
2
]
,
\mathop{\arg\min}_{\{p_{b}^{j}\}_{b=1}^{B}}\mathcal{L}_{FM}=\left[\left\|\frac{1}{T}\sum_{i=0}^{T}\mathcal{F}(c_{t}^{j})-\frac{1}{B}\sum_{b=0}^{B}\mathcal{F}(p_{b}^{j})\right\|^{2}\right],
(3)
Note that, unlike previous works
[
14
]
that apply dataset distillation to federated learning, we are the first to successfully extend this concept to WSI classification, providing a potential solution for real-world clinical applications. Furthermore, we incorporate stain normalisation into the learning process of synthetic patches, enhancing dataset distillation algorithms specifically for histopathology images. Empirically, we demonstrate that FedWSIDD outperforms these existing approaches on WSI datasets.
