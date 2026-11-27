# Federated Distillation for Whole Slide Image via Gaussian-Mixture Feature Alignment and Curriculum Integration

paper_id: semanticscholar:bdf8548527ad4318f3e1375eff6cf2d7a29d145e
tier: T2
source_used: html_arxiv
warning: none

## Intro

Histopathology image analysis using whole slide images (WSIs) plays a central role in cancer diagnosis
(
Wang et al., 2024
;
Chauhan et al., 2025
;
Tang et al., 2025
)
. Multiple Instance Learning (MIL) frameworks
(
Lu et al., 2021
;
Shao et al., 2021
)
have greatly advanced WSI classification. However, training robust MIL models requires large and diverse datasets, which are rarely available at a single institution. Privacy regulations further restrict data sharing, making cross-institutional collaboration essential yet challenging
(
Dayan et al., 2021
)
.
Federated learning (FL) provides a natural paradigm for collaborative model training without direct data exchange
(
Wen et al., 2023
;
Guan et al., 2024
;
Cong et al., 2026
)
. In real-world medical settings, institutions often differ in computational resources and modeling preferences, leading to the adoption of heterogeneous feature extractors as well as diverse MIL architectures. Such heterogeneity results in incompatible model parameter spaces across clients, posing fundamental challenges to conventional FL frameworks.
To mitigate model compatibility issues, recent federated dataset distillation (FedDD) methods
(
Jin et al., 2026
;
Jia et al., 2024
;
Zhao and Bilen, 2023
)
have been proposed, enabling clients to share synthetic datasets instead of model parameters.
While this paradigm facilitates collaboration across heterogeneous models, our preliminary results show that existing FedDD approaches often yield low-informative synthetic data, leading to notable performance degradation in local MIL models.
We identify two key reasons for this limitation. First, the mean-matching based distribution alignment used in prior works
(
Zhou et al., 2021
;
Zhao and Bilen, 2023
;
Tian et al., 2023
)
is ill-suited for WSIs, whose patch features follow multi-component distributions
(
Song et al., 2024
)
, causing severe oversimplification of morphological complexity.
Second, most methods pursue maximum compression, representing thousands of real patches with only a few synthetic samples.
This strategy becomes counterproductive for WSI datasets, which are typically small in size and exhibit high intra-class diversity at the slide level. Over-compression discards fine-grained diagnostic cues, resulting in synthetic data with limited representational richness.
Accordingly, we propose FedHD, a novel dataset distillation framework tailored for federated WSI learning.
At the local level, FedHD introduces an enhanced distribution alignment strategy that models the patch feature space as a mixture of Gaussians and aligns both the mean and covariance of each component between real and synthetic data, effectively capturing intra-slide heterogeneity. Moreover, to preserve representational richness, FedHD performs one-to-one feature distillation, generating a synthetic counterpart for each real slide rather than compressing multiple slides into a few examples. Furthermore, unlike pixel-level distillation, FedHD operates directly on patch embeddings, which naturally align with the MIL pipeline, improving training efficiency while maintaining semantic fidelity. To enhance interpretability of these synthetic embeddings, an on-demand interpretation module further reconstructs synthetic features into realistic pseudo-patches.
During federation, each client shares its distilled slides with the server, which aggregates and redistributes them to all participating institutions. To further bridge the gap between real and synthetic data, we adopt a curriculum learning strategy that gradually incorporates synthetic data into local training. Specifically, each client first optimizes its MIL model using real data to ensure stable convergence, then synthetic data from other clients are progressively introduced as auxiliary supervision once local performance saturates. This curriculum design allows the model to learn complementary knowledge distilled by other institutions in a controlled manner, mitigating domain shift and enhancing generalization.
Taken together, FedHD establishes a new direction for feature-level dataset distillation in federated pathology.
It is architecture-agnostic, and privacy-preserving, enabling personalized yet collaborative model development across heterogeneous institutions. Extensive experiments on TCGA-IDH, CAMELYON16, and CAMELYON17 demonstrate that FedHD consistently outperforms state-of-the-art federated and distillation baselines in both performance and scalability.
In summary, our contributions include: 1) a novel Gaussian-mixture feature distillation framework tailored for federated WSI learning; 2) a one-to-one feature distillation strategy that preserves diagnostic diversity by generating a synthetic counterpart for each real slide, avoiding over-compression; and 3) a curriculum-based federation strategy that progressively incorporates cross-site synthetic data into local training, enhancing generalization in a controlled manner.

## Method

3.1
Preliminary
Suppose we have
C
C
participating institutions, each maintaining its own dataset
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
C
}
\{D^{1},D^{2},\cdots,D^{C}\}
. Each
D
c
D^{c}
contains
N
N
slides represented as
{
(
x
i
,
y
i
)
}
i
=
1
N
\{(x_{i},y_{i})\}_{i=1}^{N}
, where
x
i
x_{i}
denotes a WSI and
y
i
y_{i}
is the corresponding label. Note that
N
N
may vary across institutions.
Each institution follows a standard WSI analysis pipeline:
1.
Patch Extraction:
Each
x
i
x_{i}
is partitioned into
K
K
non-overlapping image patches
{
a
k
i
}
k
=
1
K
\{a_{k}^{i}\}_{k=1}^{K}
, where
K
K
depends on the size of
x
i
x_{i}
.
2.
Feature Extraction:
A feature extractor
ℱ
\mathcal{F}
is applied to each instance in
{
a
k
i
}
k
=
1
K
\{a_{k}^{i}\}_{k=1}^{K}
to generate feature embeddings
b
k
i
=
ℱ
⁡
(
a
k
i
)
b_{k}^{i}=\mathcal{F}(a_{k}^{i})
, where
b
k
i
∈
ℝ
d
b_{k}^{i}\in\mathbb{R}^{d}
.
3.
Slide-Level Aggregation:
The resulting patch-level features
{
b
k
i
}
k
=
1
K
\{b_{k}^{i}\}_{k=1}^{K}
are aggregated using a MIL model
G
{G}
to generate a slide-level prediction for each WSI.
Globally, in a standard FL setup, the training objective is formulated as:
arg
⁡
min
{
G
c
}
c
=
1
C
⁡
ℒ
=
∑
c
=
1
C
|
D
c
|
|
𝒟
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
c
​
[
ℒ
⁡
(
G
c
,
x
,
y
)
]
\mathop{\arg\min}_{\{{G}^{c}\}_{c=1}^{C}}\mathcal{L}=\sum_{c=1}^{C}\frac{|D^{c}|}{|\mathcal{D}|}\,\mathbb{E}_{(x,y)\in D^{c}}\left[\mathcal{L}(G^{c};x,y)\right]
(1)
where
𝒟
\mathcal{D}
denotes the union of all local datasets, and
ℒ
\mathcal{L}
is a task-specific loss function. When all institutions use the same
G
c
G^{c}
, the setting simplifies to homogeneous FL. However, in real-world medical environments, variations in computational infrastructure often lead to heterogeneous
G
c
G^{c}
. In such cases, conventional gradient or parameter sharing becomes infeasible due to architectural incompatibility, necessitating alternative approaches.
3.2
Overview of FedHD
FedHD addresses these limitations by shifting from parameter aggregation to feature-level dataset distillation. As shown in Fig.
1
, instead of exchanging model weights, each client in FedHD generates a set of synthetic slides that capture the distribution of local WSIs without exposing raw data or model internals (Section
3.2.1
). These synthetic slides are then aggregated and redistributed for collaborative training in a model-agnostic manner (Section
3.2.2
).
3.2.1
Local Gaussian-Mixture Feature Alignment
To generate synthetic data without sharing raw WSIs or model parameters, FedHD performs feature-level distillation locally at each client
c
c
. Given a set of
N
N
real slides
{
x
i
(
c
)
}
i
=
1
N
\{x_{i}^{(c)}\}_{i=1}^{N}
, where each slide contains
K
K
patch-level features
{
b
k
i
,
c
}
k
=
1
K
\{b_{k}^{i,c}\}_{k=1}^{K}
, with each
b
k
i
,
c
∈
ℝ
d
b_{k}^{i,c}\in\mathbb{R}^{d}
. These features define the distribution to be distilled.
To preserve intra-slide heterogeneity, we approximate the patch feature distribution of each slide using a mixture of Gaussians:
P
real
(
c
,
i
)
≈
∑
m
=
1
M
π
m
(
c
)
​
𝒩
​
(
μ
m
(
c
,
i
)
,
Σ
m
(
c
,
i
)
)
P_{\text{real}}^{(c,i)}\approx\sum_{m=1}^{M}\pi_{m}^{(c)}\mathcal{N}(\mu_{m}^{(c,i)},\Sigma_{m}^{(c,i)})
(2)
where
μ
m
(
c
,
i
)
\mu_{m}^{(c,i)}
,
Σ
m
(
c
,
i
)
\Sigma_{m}^{(c,i)}
, and
π
m
(
c
)
\pi_{m}^{(c)}
are the mean, covariance, and mixture weight of the
m
m
-th component, estimated via GMM on
{
b
k
i
,
c
}
k
=
1
K
\{b_{k}^{i,c}\}_{k=1}^{K}
.
For each real slide
x
i
(
c
)
x_{i}^{(c)}
, we optimize a corresponding synthetic slide
h
i
(
c
)
h_{i}^{(c)}
, containing
T
T
synthetic patch embeddings (
{
p
j
i
,
c
}
j
=
1
T
\{p_{j}^{i,c}\}_{j=1}^{T}
), where each
p
j
i
,
c
∈
ℝ
d
p_{j}^{i,c}\in\mathbb{R}^{d}
is initialized as learnable parameters. This forms
N
N
synthetic slides per client. We model the synthetic feature distribution using:
P
syn
(
c
,
i
)
≈
∑
m
=
1
M
π
m
(
c
)
​
𝒩
​
(
μ
^
m
(
c
,
i
)
,
Σ
^
m
(
c
,
i
)
)
P_{\text{syn}}^{(c,i)}\approx\sum_{m=1}^{M}\pi_{m}^{(c)}\mathcal{N}(\hat{\mu}_{m}^{(c,i)},\hat{\Sigma}_{m}^{(c,i)})
(3)
where
μ
^
m
(
c
,
i
)
\hat{\mu}_{m}^{(c,i)}
and
Σ
^
m
(
c
,
i
)
\hat{\Sigma}_{m}^{(c,i)}
are computed from the synthetic features
{
p
j
i
,
c
}
j
=
1
T
\{p_{j}^{i,c}\}_{j=1}^{T}
, assigned to each component via the same GMM. To learn
h
i
(
c
)
h_{i}^{(c)}
, we enforce alignment between
P
real
(
c
,
i
)
P_{\text{real}}^{(c,i)}
and
P
syn
(
c
,
i
)
P_{\text{syn}}^{(c,i)}
following the loss below:
ℒ
align
(
c
,
i
)
=
∑
m
=
1
M
(
∥
μ
m
(
c
,
i
)
−
μ
^
m
(
c
,
i
)
∥
2
2
+
∥
Σ
m
(
c
,
i
)
−
Σ
^
m
(
c
,
i
)
∥
F
2
)
\mathcal{L}_{\text{align}}^{(c,i)}=\sum_{m=1}^{M}\left(\lVert\mu_{m}^{(c,i)}-\hat{\mu}_{m}^{(c,i)}\rVert_{2}^{2}+\lVert\Sigma_{m}^{(c,i)}-\hat{\Sigma}_{m}^{(c,i)}\rVert_{F}^{2}\right)
(4)
where
∥
⋅
∥
2
\|\cdot\|_{2}
denotes the Euclidean norm for vector differences, and
∥
⋅
∥
F
\|\cdot\|_{F}
is the Frobenius norm used to compare covariance matrices. This one-to-one distillation strategy avoids over-compression and preserves the diagnostic diversity of each real slide. The resulting synthetic slides
{
h
i
(
c
)
}
i
=
1
N
\{h_{i}^{(c)}\}_{i=1}^{N}
are retained locally for use in federation.
On-demand Interpretation via Pseudo-Patch Reconstruction.
Although the synthetic slides
{
h
i
(
c
)
}
i
=
1
N
\{h_{i}^{(c)}\}_{i=1}^{N}
preserve the diagnostic diversity of real slides, they are not inherently interpretable to human experts. To support qualitative inspection without revealing raw data, FedHD includes an optional on-demand interpretation module that reconstructs synthetic embeddings into realistic pseudo-patches.
Each client
c
c
locally trains a lightweight generator
𝒢
(
c
)
\mathcal{G}^{(c)}
that maps a synthetic feature
p
j
i
,
c
p_{j}^{i,c}
to a pseudo-patch
a
~
j
i
,
c
=
𝒢
(
c
)
​
(
p
j
i
,
c
)
\tilde{a}_{j}^{i,c}=\mathcal{G}^{(c)}(p_{j}^{i,c})
. Here, we adopt FastGAN
(
Liu et al., 2021
)
as the backbone due to its efficiency and effectiveness in low-data regimes. The generator
𝒢
(
c
)
\mathcal{G}^{(c)}
and discriminator
D
(
c
)
D^{(c)}
are trained jointly with the following adversarial loss:
ℒ
GAN
(
c
)
\displaystyle\mathcal{L}_{\text{GAN}}^{(c)}
=
𝔼
a
∼
𝒜
(
c
)
​
[
log
⁡
D
(
c
)
​
(
a
)
]
\displaystyle=\mathbb{E}_{a\sim\mathcal{A}^{(c)}}\left[\log D^{(c)}(a)\right]
+
𝔼
h
∼
𝒫
(
c
)
​
[
log
⁡
(
1
−
D
(
c
)
​
(
𝒢
(
c
)
​
(
h
)
)
)
]
\displaystyle\quad+\mathbb{E}_{h\sim\mathcal{P}^{(c)}}\left[\log\left(1-D^{(c)}(\mathcal{G}^{(c)}(h))\right)\right]
(5)
where
𝒜
(
c
)
\mathcal{A}^{(c)}
denotes the real patch distribution and
𝒫
(
c
)
\mathcal{P}^{(c)}
the set of synthetic features. To promote semantic fidelity, we add a patch-level reconstruction loss:
ℒ
rec
(
c
)
=
𝔼
(
a
,
h
)
​
[
‖
𝒢
(
c
)
​
(
h
)
−
a
‖
1
]
\mathcal{L}_{\text{rec}}^{(c)}=\mathbb{E}_{(a,h)}\left[\|\mathcal{G}^{(c)}(h)-a\|_{1}\right]
(6)
The overall interpretation objective combines both losses:
ℒ
interp
(
c
)
=
ℒ
GAN
(
c
)
+
λ
rec
​
ℒ
rec
(
c
)
\mathcal{L}_{\text{interp}}^{(c)}=\mathcal{L}_{\text{GAN}}^{(c)}+\lambda_{\text{rec}}\mathcal{L}_{\text{rec}}^{(c)}
(7)
where
λ
rec
\lambda_{\text{rec}}
balances realism and reconstruction accuracy.
3.2.2
Curriculum-Based Federation
After completing local feature distillation, each client
c
c
transmits its synthetic slides
{
h
i
(
c
)
}
i
=
1
N
\{h_{i}^{(c)}\}_{i=1}^{N}
(i.e., their distilled feature tensors) along with the corresponding slide labels to a central server. The server aggregates these slides from all clients and redistributes a global pool of synthetic slides to each participant. To ensure privacy and prevent self-training on synthetic data, each client only receives slides generated by other clients:
ℋ
global
(
c
)
=
⋃
c
′
∈
{
1
,
…
,
C
}
∖
{
c
}
{
h
i
c
′
}
i
=
1
N
\mathcal{H}_{\text{global}}^{(c)}=\bigcup_{c^{\prime}\in\{1,\dots,C\}\setminus\{c\}}\{h_{i}^{c^{\prime}}\}_{i=1}^{N}
(8)
Although the received
ℋ
global
(
c
)
\mathcal{H}_{\text{global}}^{(c)}
are aligned with corresponding real patch distributions via
ℒ
align
\mathcal{L}_{\text{align}}
, they may still lack sufficient discriminability. To address this, FedHD adopts a curriculum strategy: each client first trains its MIL model on real data for stable convergence, then progressively incorporates synthetic data from other clients. To further mitigate potential label noise in cross-client synthetic features, we replace standard cross-entropy with the Generalized Cross-Entropy (GCE) loss
(
Zhang and Sabuncu, 2018
)
:
ℒ
GCE
​
(
p
,
y
)
=
1
−
p
y
q
q
,
q
∈
(
0
,
1
]
\mathcal{L}_{\text{GCE}}(p,y)=\frac{1-p_{y}^{q}}{q},\quad q\in(0,1]
(9)
where
p
y
p_{y}
is the predicted probability for class
y
y
, and
q
q
controls the robustness–accuracy trade-off. When
q
→
1
q\to 1
, GCE reduces to MAE; when
q
→
0
q\to 0
, it approaches CE. The overall training objective at client
c
c
is:
ℒ
local
(
c
)
=
ℒ
real
(
c
)
+
ℒ
GCE
(
c
)
⋅
𝕀
⁡
(
t
≥
t
0
)
\mathcal{L}_{\text{local}}^{(c)}=\mathcal{L}_{\text{real}}^{(c)}+\mathcal{L}_{\text{GCE}}^{(c)}\cdot\mathbb{I}(t\geq t_{0})
(10)
where
t
t
is the current training epoch, and
t
0
t_{0}
denotes the curriculum threshold. The indicator function
𝕀
⁡
(
t
≥
t
0
)
\mathbb{I}(t\geq t_{0})
ensures that synthetic data is only used once the model has reached a stable baseline on real data. This design allows FedHD to incorporate
ℋ
global
(
c
)
\mathcal{H}_{\text{global}}^{(c)}
in a controlled manner, improving generalization without sacrificing model stability.
