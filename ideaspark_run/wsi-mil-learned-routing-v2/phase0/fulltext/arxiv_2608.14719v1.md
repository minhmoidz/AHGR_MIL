# DeCo-MIL: Debiased Counterfactual Reasoning for Long-Tailed Whole Slide Image Analysis

paper_id: arxiv:2608.14719v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Advances in deep learning and computing power have driven the adoption of computational pathology in diagnosis. However, a whole slide image (WSI) is a gigapixel pathology scan that cannot be processed at full resolution, while pixel- or region-level annotation is prohibitively expensive. Multiple instance learning (MIL) has thus become the dominant paradigm for WSI analysis using only slide-level annotations. In MIL, a WSI is tessellated into thousands of patches after non-tissue background removal; the patches are then encoded by a pretrained encoder and aggregated into a bag-level representation for classification.
Figure 1:
The nested dual long-tail:
(a) the inter-slide class long tail, (b) the intra-slide long tail of instance-level discriminative evidence.
Research on MIL for WSIs advances along two complementary directions—stronger
patch representations and more expressive aggregation—steadily improving
overall accuracy. These advances, however, implicitly assume a balanced label
distribution. In real clinical data, diagnostic categories are heavily
long-tailed: common subtypes dominate while rare yet critical categories have
few samples. Under such skew, MIL models overfit head classes and underfit tail
classes, weakening tail recognition and overall reliability.
We argue that the difficulty of long-tailed WSI classification does not arise from a single source of imbalance, but from a
nested dual long-tail
. At the outer level, the numbers of slides across diagnostic categories follow a long-tailed distribution. At the inner level, instance-level discriminative evidence within each slide is also long-tailed: only a small subset of instances in a bag carries diagnostic information, while most correspond to common tissue patterns or redundant, non-discriminative content.
The two levels are therefore not independent: tail classes already contain fewer training slides, while their limited discriminative evidence is further obscured by abundant redundant instances within each bag. This coupling makes slide-level class rebalancing alone insufficient to fully recover tail-class performance.
Existing long-tailed WSI methods, including MDE-MIL
(
Ling et al. 2026
)
and SC-MIL
(
Juyal et al. 2024
)
, improve tail recognition through multimodal ensemble learning or supervised contrastive learning. However, how to explicitly identify and preserve sparse diagnostic morphologies within tail-class bags remains underexplored.
A natural way to expose this evidence is to score each region by counterfactual attribution—replacing a region and observing how the prediction changes; however, under a long tail the model’s posterior is distorted by class frequency, so reading it directly keeps tail evidence hidden, and the attribution must be performed after debiasing.
We therefore propose
DeCo-MIL
, a WSI classification method that jointly addresses the nested dual long-tail problem through debiased counterfactual reasoning. At the inner level, we perform counterfactual interventions by replacing each tissue anchor with a matched normal prototype and use frequency-debiased counterfactual contributions to guide redundancy masking, thereby uncovering buried tail-class evidence. At the outer level, we construct anchor-stratified pseudo-bags from the redundancy-reduced subset and oversample tail-class slides, further amplifying at the slide level the tail evidence recovered in the preceding step.
Our contributions are summarized as follows:
•
We characterize long-tailed WSI classification as a nested dual long-tail and empirically reveal the coupling between its class-level and instance-level evidence long tails.
•
We introduce debiased counterfactual-guided redundancy masking to identify and preserve scarce intra-slide discriminative evidence.
•
We develop tail-aware stratified pseudo-bag augmentation to alleviate the inter-slide class long tail.
•
Experiments on three long-tailed WSI benchmarks demonstrate that our method outperforms the baseline methods in both tail-class and overall performance.

## Method

Problem Formulation
After background removal, a whole-slide image (WSI) is divided into a large number of patches.
Multiple instance learning (MIL) represents each slide as a bag of instances and uses only slide-level supervision. Let
𝒟
=
{
(
X
i
,
y
i
)
}
i
=
1
M
\mathcal{D}=\{(X_{i},y_{i})\}_{i=1}^{M}
denote the training set, where
X
i
X_{i}
contains
N
i
N_{i}
patches and
y
i
∈
{
1
,
…
,
C
}
y_{i}\in\{1,\ldots,C\}
is the slide-level label. A frozen encoder
ϕ
\phi
maps the
n
n
-th patch to an
ℓ
2
\ell_{2}
-normalized feature:
x
i
,
n
=
ϕ
⁡
(
patch
i
,
n
)
∥
ϕ
⁡
(
patch
i
,
n
)
∥
2
∈
ℝ
d
.
x_{i,n}=\frac{\phi(\mathrm{patch}_{i,n})}{\lVert\phi(\mathrm{patch}_{i,n})\rVert_{2}}\in\mathbb{R}^{d}.
(1)
The resulting bag is
X
i
=
{
x
i
,
n
}
n
=
1
N
i
X_{i}=\{x_{i,n}\}_{n=1}^{N_{i}}
. An MIL aggregator
g
g
summarizes the instances into a slide representation, from which a classifier
h
h
predicts the class probabilities:
p
i
=
softmax
⁡
(
h
⁡
(
g
⁡
(
X
i
)
)
)
.
p_{i}=\operatorname{softmax}\left(h\left(g(X_{i})\right)\right).
(2)
Inter-slide Class Long Tail.
Let
n
c
n_{c}
be the number of training slides in class
c
c
, with
n
1
≥
n
2
≥
⋯
≥
n
C
n_{1}\geq n_{2}\geq\cdots\geq n_{C}
. We measure the skew of the class distribution by the imbalance ratio
IR
=
max
c
⁡
n
c
min
c
⁡
n
c
.
\mathrm{IR}=\frac{\max_{c}n_{c}}{\min_{c}n_{c}}.
(3)
When
IR
\mathrm{IR}
is large, slide-level supervision is dominated by head classes, biasing the model against tail classes.
Intra-slide Long Tail of Instance-level Discriminative Evidence.
Within each instance bag, the discriminative contributions of individual instances follow a highly skewed, long-tailed distribution:
only a small fraction of patches carry the dominant diagnostic evidence, whereas the majority correspond to normal tissue or non-discriminative redundancy. Since instance-level annotations are unavailable, this evidence distribution cannot be directly observed. The subsequent Visualization and Analysis section provides empirical support for the intra-slide long tail of instance-level discriminative evidence and its coupling with the class-level long tail through an analysis of debiased counterfactual contributions.
Method Overview
As illustrated in Fig.
2
, DeCo-MIL follows three
stages. In Stage 0, a standard MIL model is trained on the
original bags and frozen as
f
judge
f_{\mathrm{judge}}
. In Stage 1,
the frozen judge estimates debiased counterfactual
contributions for shared morphology anchors and maps them
to anchor-specific masking ratios. In Stage 2, these masking
ratios are used to construct redundancy-reduced bags and
anchor-stratified pseudo-bags for training
f
final
f_{\mathrm{final}}
with tail-aware oversampling and
consistency regularization. Only
f
final
f_{\mathrm{final}}
is used for
inference.
Debiased Counterfactual-Guided Redundancy Masking
DeCo-MIL intervenes on groups of morphologically related instances rather than individual patches. We apply global K-means clustering to all training patch features and obtain
K
=
64
K=64
fixed morphology prototypes
{
H
k
}
k
=
1
K
\{H_{k}\}_{k=1}^{K}
. Each patch is assigned to its nearest anchor by cosine similarity:
z
n
=
arg
​
max
k
cos
(
x
n
,
H
k
)
.
z_{n}=\operatorname*{arg\,max}_{k}\cos(x_{n},H_{k}).
(4)
Because the prototypes are shared across the training set, they provide a common feature-space reference across slides. We additionally cluster patches from normal slides and select, for each
H
k
H_{k}
, the most similar normal prototype
q
^
k
\hat{q}_{k}
.
For anchor
k
k
in slide
X
X
, we perform a model-level counterfactual intervention
do
⁡
(
x
n
=
q
^
k
)
\mathrm{do}(x_{n}=\hat{q}_{k})
for all instances assigned to that anchor while leaving the remaining instances unchanged. Let
X
do
⁡
(
k
)
=
{
x
~
n
(
k
)
}
n
=
1
N
X^{\mathrm{do}(k)}=\{\tilde{x}_{n}^{(k)}\}_{n=1}^{N}
denote the intervened bag, where
x
~
n
(
k
)
=
{
q
^
k
,
z
n
=
k
,
x
n
,
z
n
≠
k
.
\tilde{x}_{n}^{(k)}=\begin{cases}\hat{q}_{k},&z_{n}=k,\\
x_{n},&z_{n}\neq k.\end{cases}
(5)
This intervention asks how the frozen model’s diagnosis would change if the
k
k
-th morphology were replaced by its matched normal counterpart. Compared with zeroing or random noise, normal-prototype replacement helps reduce intervention-induced feature shift.
We next evaluate the prediction change using the frozen judge model. Since class frequency can bias its posterior toward head classes, we calibrate the judge logits using the training prior
π
c
=
n
c
/
∑
c
′
n
c
′
\pi_{c}=n_{c}/\sum_{c^{\prime}}n_{c^{\prime}}
, following prior-aware logit
adjustment
(
Menon et al. 2021
)
:
p
′
​
(
c
∣
X
)
=
softmax
⁡
(
f
judge
​
(
X
)
−
τ
​
log
⁡
π
)
c
.
p^{\prime}(c\mid X)=\operatorname{softmax}\!\left(f_{\mathrm{judge}}(X)-\tau\log\pi\right)_{c}.
(6)
Here,
τ
\tau
controls the calibration strength, and is set to
1.0
1.0
for all datasets. The debiased counterfactual contribution of anchor
k
k
to class
c
c
is the difference in debiased log-probability before and after the
intervention:
E
′
k
c
=
log
⁡
p
′
​
(
c
∣
X
)
−
log
⁡
p
′
​
(
c
∣
X
do
⁡
(
k
)
)
.
{E^{\prime}}_{k}^{\,c}=\log p^{\prime}(c\mid X)-\log p^{\prime}\!\left(c\mid X^{\mathrm{do}(k)}\right).
(7)
For the ground-truth class
y
y
, a large
E
′
k
y
{E^{\prime}}_{k}^{\,y}
indicates that replacing anchor
k
k
substantially decreases the probability of the ground-truth class, suggesting that the anchor carries discriminative evidence. A contribution close to zero instead indicates likely redundancy.
To penalize non-specific anchors that also support competing classes, we define
y
~
=
arg
⁡
max
c
≠
y
​
p
′
​
(
c
∣
X
)
\tilde{y}=\arg\max_{c\neq y}p^{\prime}(c\mid X)
as the highest-probability
non-ground-truth class under the frequency-calibrated prediction of the
original slide.
We define the anchor score as:
s
k
=
E
′
k
y
−
λ
​
E
′
k
y
~
.
s_{k}={E^{\prime}}_{k}^{\,y}-\lambda\,{E^{\prime}}_{k}^{\,\tilde{y}}.
(8)
Equivalently,
s
k
=
λ
⁡
(
E
k
′
y
−
E
k
′
y
~
)
+
(
1
−
λ
)
​
E
k
′
y
s_{k}=\lambda(E_{k}^{\prime y}-E_{k}^{\prime\tilde{y}})+(1-\lambda)E_{k}^{\prime y}
balances class-specific contrast with
frequency-calibrated ground-truth contribution. Based on sensitivity analysis, we set
λ
=
0.6
\lambda=0.6
for all datasets,
thereby retaining the frequency-calibrated normalization term in
s
k
s_{k}
.
We apply slide-wise min-max normalization to the anchor scores, denoted by
Norm
⁡
(
s
k
)
\mathrm{Norm}(s_{k})
, with
ϵ
=
10
−
8
\epsilon=10^{-8}
added to the denominator for
numerical stability, and map them to masking ratios:
r
k
=
r
max
​
[
1
−
Norm
⁡
(
s
k
)
]
.
r_{k}=r_{\max}\left[1-\mathrm{Norm}(s_{k})\right].
(9)
Here,
r
max
<
1
r_{\max}<1
is the maximum masking ratio. High-contribution anchors receive smaller masking ratios and are preferentially retained, whereas low-contribution anchors are more aggressively removed. We set
r
k
=
0
r_{k}=0
for normal slides. All masking ratios are computed offline before final model training; instance-level random removal is performed online as described next.
Tail-Aware Pseudo-Bag Augmentation
Although the preceding redundancy-masking stage recovers discriminative evidence within each bag, tail classes still suffer from limited slide-level samples. We therefore construct stratified pseudo-bags from redundancy-reduced bags and combine them with class-aware oversampling.
For slide
X
X
, let
G
k
G_{k}
be the instance set assigned to anchor
k
k
, and let
𝒦
=
{
k
:
G
k
≠
∅
}
\mathcal{K}=\{k:G_{k}\neq\varnothing\}
denote the set of its non-empty anchor indices. Based on
r
k
r_{k}
, we randomly retain instances from each anchor to obtain the redundancy-reduced bag:
X
∗
=
⋃
k
∈
𝒦
RandSubset
⁡
(
G
k
,
⌊
(
1
−
r
k
)
​
|
G
k
|
⌉
)
.
\displaystyle X^{*}=\bigcup_{k\in\mathcal{K}}\operatorname{RandSubset}\Bigl(G_{k},\,\bigl\lfloor(1-r_{k})|G_{k}|\bigr\rceil\Bigr).
(10)
Here,
RandSubset
⁡
(
G
,
m
)
\operatorname{RandSubset}(G,m)
uniformly samples
m
m
instances without replacement, and
⌊
⋅
⌉
\lfloor\cdot\rceil
denotes nearest-integer rounding. With fixed masking
ratios, retained instances are resampled at each visit,
providing instance-level augmentation.
We then construct pseudo-bags by stratified sampling over
the retained anchors. Let
G
k
∗
G_{k}^{*}
be the instances of anchor
k
k
retained in
X
∗
X^{*}
, and let
𝒦
∗
=
{
k
∈
𝒦
:
G
k
∗
≠
∅
}
\mathcal{K}^{*}=\{k\in\mathcal{K}:G_{k}^{*}\neq\emptyset\}
.
The
m
m
-th pseudo-bag is
B
(
m
)
=
⋃
k
∈
𝒦
⋆
RandSubset
⁡
(
G
k
⋆
,
max
⁡
{
1
,
⌊
ρ
​
|
G
k
⋆
|
⌉
}
)
,
B^{(m)}=\bigcup_{\!k\in\mathcal{K}^{\star}}\operatorname{RandSubset}\!\left(G_{k}^{\star},\max\{1,\lfloor\rho|G_{k}^{\star}|\rceil\}\right),
(11)
where the sampling ratio is fixed at
ρ
=
0.5
\rho=0.5
. The lower bound of one prevents any retained anchor from being omitted, reducing the risk that a discriminative anchor is absent from a pseudo-bag. At every visit, we independently generate
M
pb
=
3
M_{\mathrm{pb}}=3
pseudo-bags inheriting the source-slide
label
y
y
.
Class-level rebalancing is implemented through tail-aware oversampling. Let
n
max
n_{\max}
be the size of the largest class. A slide from class
c
c
is sampled
a
c
a_{c}
times per epoch:
a
c
=
clip
⁡
(
round
⁡
[
(
n
max
n
c
)
α
]
,
1
,
cap
)
,
a_{c}=\operatorname{clip}\left(\operatorname{round}\left[\left(\frac{n_{\max}}{n_{c}}\right)^{\alpha}\right],1,\mathrm{cap}\right),
(12)
where
α
\alpha
controls the oversampling strength and
cap
\mathrm{cap}
limits the maximum number of repetitions; we
set
cap
=
8
\mathrm{cap}=8
across datasets. Tail-class slides are thus sampled more frequently, and each sampling generates different redundancy-reduced bags and pseudo-bags. The resulting
X
∗
X^{*}
and pseudo-bags are used by the main and auxiliary branches, respectively.
Method
Camelyon+-LT (IR=30)
PANDA-LT (IR=50)
TissueNet-LT (IR=10)
ACC(%)
AUC(%)
F1(%)
Tail-F1(%)
ACC(%)
AUC(%)
F1(%)
Tail-F1(%)
ACC(%)
AUC(%)
F1(%)
Tail-F1(%)
AB-MIL
61.56
2.54
61.56_{\scriptscriptstyle 2.54}
87.76
1.69
87.76_{\scriptscriptstyle 1.69}
52.46
2.71
52.46_{\scriptscriptstyle 2.71}
0.00
0.00
0.00_{\scriptscriptstyle 0.00}
51.28
0.83
51.28_{\scriptscriptstyle 0.83}
86.74
0.36
86.74_{\scriptscriptstyle 0.36}
45.90
1.30
45.90_{\scriptscriptstyle 1.30}
19.85
3.38
19.85_{\scriptscriptstyle 3.38}
56.67
1.05
56.67_{\scriptscriptstyle 1.05}
83.06
0.96
83.06_{\scriptscriptstyle 0.96}
49.64
0.81
49.64_{\scriptscriptstyle 0.81}
0.00
0.00
0.00_{\scriptscriptstyle 0.00}
CLAM-SB
63.75
1.53
63.75_{\scriptscriptstyle 1.53}
89.43
0.59
89.43_{\scriptscriptstyle 0.59}
54.54
1.61
54.54_{\scriptscriptstyle 1.61}
0.00
0.00
0.00_{\scriptscriptstyle 0.00}
49.48
0.50
49.48_{\scriptscriptstyle 0.50}
86.80
0.32
86.80_{\scriptscriptstyle 0.32}
41.74
0.84
41.74_{\scriptscriptstyle 0.84}
6.76
3.22
6.76_{\scriptscriptstyle 3.22}
55.50
0.41
55.50_{\scriptscriptstyle 0.41}
81.96
0.43
81.96_{\scriptscriptstyle 0.43}
48.42
0.30
48.42_{\scriptscriptstyle 0.30}
0.00
0.00
0.00_{\scriptscriptstyle 0.00}
CLAM-MB
61.88
0.77
61.88_{\scriptscriptstyle 0.77}
80.46
0.36
80.46_{\scriptscriptstyle 0.36}
52.84
0.82
52.84_{\scriptscriptstyle 0.82}
0.00
0.00
0.00_{\scriptscriptstyle 0.00}
51.40
0.84
51.40_{\scriptscriptstyle 0.84}
86.93
0.28
86.93_{\scriptscriptstyle 0.28}
45.70
1.68
45.70_{\scriptscriptstyle 1.68}
18.40
5.21
18.40_{\scriptscriptstyle 5.21}
59.50
0.85
59.50_{\scriptscriptstyle 0.85}
83.82
0.57
83.82_{\scriptscriptstyle 0.57}
52.75
1.47
52.75_{\scriptscriptstyle 1.47}
3.67
4.87
3.67_{\scriptscriptstyle 4.87}
DS-MIL
64.69
3.64
64.69_{\scriptscriptstyle 3.64}
88.65
2.31
88.65_{\scriptscriptstyle 2.31}
55.67
3.55
55.67_{\scriptscriptstyle 3.55}
0.00
0.00
0.00_{\scriptscriptstyle 0.00}
57.40
1.23
57.40_{\scriptscriptstyle 1.23}
88.32
0.35
88.32_{\scriptscriptstyle 0.35}
55.18
1.50
55.18_{\scriptscriptstyle 1.50}
41.68
6.15
41.68_{\scriptscriptstyle 6.15}
62.83
2.51
62.83_{\scriptscriptstyle 2.51}
86.16
1.86
86.16_{\scriptscriptstyle 1.86}
57.47
1.70
57.47_{\scriptscriptstyle 1.70}
15.48
4.37
15.48_{\scriptscriptstyle 4.37}
TransMIL
63.12
3.06
63.12_{\scriptscriptstyle 3.06}
83.82
2.48
83.82_{\scriptscriptstyle 2.48}
56.59
4.30
56.59_{\scriptscriptstyle 4.30}
14.37
9.74
14.37_{\scriptscriptstyle 9.74}
53.35
1.49
53.35_{\scriptscriptstyle 1.49}
85.46
1.10
85.46_{\scriptscriptstyle 1.10}
51.08
2.31
51.08_{\scriptscriptstyle 2.31}
40.61
8.21
40.61_{\scriptscriptstyle 8.21}
63.33
2.64
63.33_{\scriptscriptstyle 2.64}
86.36
1.61
86.36_{\scriptscriptstyle 1.61}
60.53
3.29
60.53_{\scriptscriptstyle 3.29}
26.96
10.54
26.96_{\scriptscriptstyle 10.54}
ILRA-MIL
64.69
3.22
64.69_{\scriptscriptstyle 3.22}
88.73
1.27
88.73_{\scriptscriptstyle 1.27}
56.77
4.22
56.77_{\scriptscriptstyle 4.22}
6.93
5.66
6.93_{\scriptscriptstyle 5.66}
58.02
0.85
58.02_{\scriptscriptstyle 0.85}
88.47
0.32
88.47_{\scriptscriptstyle 0.32}
56.60
0.69
56.60_{\scriptscriptstyle 0.69}
45.67
2.82
45.67_{\scriptscriptstyle 2.82}
62.83
2.27
62.83_{\scriptscriptstyle 2.27}
84.66
0.98
84.66_{\scriptscriptstyle 0.98}
60.96
2.87
60.96_{\scriptscriptstyle 2.87}
35.42
7.23
35.42_{\scriptscriptstyle 7.23}
MHIM-MIL
62.19
1.53
62.19_{\scriptscriptstyle 1.53}
88.17
1.09
88.17_{\scriptscriptstyle 1.09}
53.15
1.96
53.15_{\scriptscriptstyle 1.96}
0.00
0.00
0.00_{\scriptscriptstyle 0.00}
56.85
0.77
56.85_{\scriptscriptstyle 0.77}
87.62
0.32
87.62_{\scriptscriptstyle 0.32}
55.38
1.38
55.38_{\scriptscriptstyle 1.38}
45.04
3.31
45.04_{\scriptscriptstyle 3.31}
63.50
2.91
63.50_{\scriptscriptstyle 2.91}
84.99
1.45
84.99_{\scriptscriptstyle 1.45}
59.35
4.34
59.35_{\scriptscriptstyle 4.34}
20.67
13.81
20.67_{\scriptscriptstyle 13.81}
MiCo-MIL
60.00
1.59
60.00_{\scriptscriptstyle 1.59}
87.27
1.38
87.27_{\scriptscriptstyle 1.38}
51.21
1.44
51.21_{\scriptscriptstyle 1.44}
4.71
5.76
4.71_{\scriptscriptstyle 5.76}
54.82
2.17
54.82_{\scriptscriptstyle 2.17}
87.04
0.69
87.04_{\scriptscriptstyle 0.69}
52.46
2.51
52.46_{\scriptscriptstyle 2.51}
37.86
5.81
37.86_{\scriptscriptstyle 5.81}
66.83
3.63
66.83_{\scriptscriptstyle 3.63}
87.72
0.65
87.72_{\scriptscriptstyle 0.65}
65.09
4.36
65.09_{\scriptscriptstyle 4.36}
41.01
8.38
41.01_{\scriptscriptstyle 8.38}
AMD-MIL
61.56
2.72
61.56_{\scriptscriptstyle 2.72}
84.74
3.29
84.74_{\scriptscriptstyle 3.29}
54.16
2.50
54.16_{\scriptscriptstyle 2.50}
14.60
12.15
14.60_{\scriptscriptstyle 12.15}
57.02
1.09
57.02_{\scriptscriptstyle 1.09}
87.74
0.42
87.74_{\scriptscriptstyle 0.42}
55.18
1.53
55.18_{\scriptscriptstyle 1.53}
43.86
3.25
43.86_{\scriptscriptstyle 3.25}
63.67
1.35
63.67_{\scriptscriptstyle 1.35}
85.50
0.60
85.50_{\scriptscriptstyle 0.60}
62.53
1.11
62.53_{\scriptscriptstyle 1.11}
36.81
3.44
36.81_{\scriptscriptstyle 3.44}
WiKG-MIL
63.12
3.37
63.12_{\scriptscriptstyle 3.37}
89.38
2.56
89.38_{\scriptscriptstyle 2.56}
57.00
4.09
57.00_{\scriptscriptstyle 4.09}
15.82
5.24
15.82_{\scriptscriptstyle 5.24}
59.27
1.84
59.27_{\scriptscriptstyle 1.84}
88.55
0.73
88.55_{\scriptscriptstyle 0.73}
57.81
2.46
57.81_{\scriptscriptstyle 2.46}
44.85
5.02
44.85_{\scriptscriptstyle 5.02}
63.83
1.25
63.83_{\scriptscriptstyle 1.25}
85.07
0.37
85.07_{\scriptscriptstyle 0.37}
61.92
1.12
61.92_{\scriptscriptstyle 1.12}
36.12
5.40
36.12_{\scriptscriptstyle 5.40}
MDE-MIL
60.62
1.82
60.62_{\scriptscriptstyle 1.82}
85.83
2.56
85.83_{\scriptscriptstyle 2.56}
52.95
2.70
52.95_{\scriptscriptstyle 2.70}
17.81
4.95
17.81_{\scriptscriptstyle 4.95}
56.08
1.62
56.08_{\scriptscriptstyle 1.62}
86.79
0.97
86.79_{\scriptscriptstyle 0.97}
54.66
2.43
54.66_{\scriptscriptstyle 2.43}
45.52
6.75
45.52_{\scriptscriptstyle 6.75}
65.50
1.72
65.50_{\scriptscriptstyle 1.72}
87.24
0.50
87.24_{\scriptscriptstyle 0.50}
64.09
1.68
64.09_{\scriptscriptstyle 1.68}
39.39
4.22
39.39_{\scriptscriptstyle 4.22}
DeCo-MIL
68.44
1.17
\mathbf{68.44}_{\scriptscriptstyle\mathbf{1.17}}
91.08
0.36
\mathbf{91.08}_{\scriptscriptstyle\mathbf{0.36}}
64.65
1.11
\mathbf{64.65}_{\scriptscriptstyle\mathbf{1.11}}
36.63
4.13
\mathbf{36.63}_{\scriptscriptstyle\mathbf{4.13}}
59.82
0.39
\mathbf{59.82}_{\scriptscriptstyle\mathbf{0.39}}
88.63
0.20
\mathbf{88.63}_{\scriptscriptstyle\mathbf{0.20}}
59.49
0.43
\mathbf{59.49}_{\scriptscriptstyle\mathbf{0.43}}
53.07
1.34
\mathbf{53.07}_{\scriptscriptstyle\mathbf{1.34}}
67.17
3.14
\mathbf{67.17}_{\scriptscriptstyle\mathbf{3.14}}
88.89
0.54
\mathbf{88.89}_{\scriptscriptstyle\mathbf{0.54}}
66.69
3.28
\mathbf{66.69}_{\scriptscriptstyle\mathbf{3.28}}
47.99
5.68
\mathbf{47.99}_{\scriptscriptstyle\mathbf{5.68}}
Table 1:
Comparison with baseline methods on three long-tailed pathology datasets. Subscripts denote standard deviations.
Figure 3:
Overall and group-wise F1 scores of different methods on three long-tailed pathology datasets.
Training Objective
The final
model is optimized using
ℒ
final
=
ℒ
main
+
ℒ
pseudo
+
β
​
ℒ
cons
,
\mathcal{L}_{\mathrm{final}}=\mathcal{L}_{\mathrm{main}}+\mathcal{L}_{\mathrm{pseudo}}+\beta\mathcal{L}_{\mathrm{cons}},
(13)
where
ℒ
main
\mathcal{L}_{\mathrm{main}}
applies cross-entropy
supervision to the redundancy-reduced bag
X
∗
X^{*}
, and
ℒ
pseudo
\mathcal{L}_{\mathrm{pseudo}}
averages the cross-entropy
losses over the
M
pb
M_{\mathrm{pb}}
pseudo-bags using their
source-slide label
y
y
.
To reduce the prediction variance caused by random pseudo-bag
sampling, we further encourage pseudo-bags from the same slide
to produce consistent predictions. Let
p
(
m
)
p^{(m)}
denote the predicted distribution of pseudo-bag
B
(
m
)
B^{(m)}
and
p
¯
=
1
M
pb
​
∑
m
=
1
M
pb
p
(
m
)
\bar{p}=\frac{1}{M_{\mathrm{pb}}}\sum_{m=1}^{M_{\mathrm{pb}}}p^{(m)}
their mean
prediction. The consistency loss is defined as:
ℒ
cons
=
1
M
pb
∑
m
=
1
M
pb
KL
(
p
(
m
)
∥
p
¯
)
.
\mathcal{L}_{\mathrm{cons}}=\frac{1}{M_{\mathrm{pb}}}\sum_{m=1}^{M_{\mathrm{pb}}}\operatorname{KL}\left(p^{(m)}\,\|\,\bar{p}\right).
(14)
Here,
β
\beta
controls the consistency regularization and is set to
0.5
0.5
for all datasets.
At inference, only
f
final
f_{\mathrm{final}}
is retained and applied
to the original full bag
X
X
; the judge model, redundancy
masking, and pseudo-bag construction are used only during training.
