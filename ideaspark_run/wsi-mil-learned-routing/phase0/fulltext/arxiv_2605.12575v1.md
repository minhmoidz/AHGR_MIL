# Are Compact Rationales Free? Measuring Tile Selection Headroom in Frozen WSI-MIL

paper_id: arxiv:2605.12575v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Whole-slide image (WSI) classification plays a central role in computational pathology, supporting cancer subtyping, grading, and prognosis. The dominant approach extracts patch features with a frozen foundation encoder, aggregates them through a MIL backbone, and trains on slide-level labels alone
[
1
,
2
,
3
,
4
]
. This pipeline reaches competitive diagnostic accuracy across several benchmarks
[
5
,
6
]
, but the full-bag prediction remains opaque: it gives a single slide label without surfacing the tiles that support it.
Figure 1
:
Selection headroom for post-hoc rationale highlighting in frozen WSI-MIL: a frozen MIL classifier produces an opaque slide-level prediction, FOCI selects a compact output-consistent tile subset that recovers it, and selection headroom across backbones determines when such compact rationales exist. On TransMIL, relative to its documented CLS-proxy ranking, FOCI reduces MSK by 32–56% across the three benchmarks while leaving the full-bag classifier unchanged.
Attention scores are commonly repurposed as post-hoc explanations
[
7
,
8
,
9
]
, but high attention does not by itself answer whether a compact subset can recover the model output; in some settings, attention can reflect aggregation or training dynamics rather than an output-consistent rationale
[
10
,
11
]
. Such rationale highlighting may support downstream review by surfacing candidate regions for inspection, but we do not evaluate reader performance or claim clinical sufficiency.
To address this gap, we study post-hoc rationale highlighting for frozen WSI-MIL classifiers: given a trained classifier, can its slide-level prediction be recovered from a compact, output-consistent tile subset without retraining the backbone? Figure
1
summarizes this audit setting. We instantiate this question with Finding Optimal Contextual Instances (FOCI), a lightweight rationale-readout layer attached to any backbone exposing per-tile features without modifying the
existing inference pipeline.
We adapt perturbation-curve evaluation to WSI-MIL through an insertion-style
Sequential Reveal Protocol
(SRP): tiles are revealed in rank order and the frozen classifier’s confidence is tracked as a function of
K
K
. We summarize this curve with AUKC, Minimum Sufficient
K
K
(MSK; the smallest
K
K
that reaches
κ
\kappa
), and Reach (fraction of slides reaching
κ
\kappa
). SRP applies to any per-tile ranking, making it a backbone-agnostic operating-point analysis. We further introduce the
Selection Headroom Index
(SHI) to quantify per-backbone compression of FOCI relative to the frozen backbone’s own ranking, and we triangulate compactness with deletion-based perturbation and selected-only downstream evaluation (§
4
).
Across three datasets—TCGA-NSCLC, TCGA-BRCA
[
12
]
, and PANDA
[
13
]
—and seven MIL backbones, FOCI reveals that compact post-hoc rationales are selection-headroom dependent rather than universally available. Soft-aggregation backbones with rationale-compression headroom can be highlighted with a small tile subset, near-minimal attention-pooling baselines enter a selection-saturation regime, and hard-selection backbones can conflict with an external readout. This architecture-dependent pattern is not captured by slide-level AUC alone.
In summary, we present three contributions:
•
We formulate post-hoc rationale highlighting as a model-level audit layer for frozen WSI-MIL classifiers: the full-bag classifier remains unchanged, and sufficiency is used strictly in the model-output sense rather than as clinical or pathologist-level diagnostic sufficiency.
•
We introduce
FOCI
, a lightweight rationale-readout module trained with keep/drop model-output sufficiency and exclusion objectives, and evaluate ranked subsets with SRP, MSK, AUKC, Reach, and SHI.
•
We show that compact rationale highlighting is architecture-dependent: soft-aggregation backbones can admit compact rationales, selection-saturation regimes leave little room to improve, and hard-selection backbones can conflict with an external selector. Deletion-based perturbation and selected-only downstream evaluation provide complementary checks, with per-backbone SHI values reported in §
4.3
.
Although we do not evaluate reader-level performance, the resulting candidate rationales provide a compact, reviewable view of when frozen MIL predictions can be localized to small output-consistent subsets.

## Method

3.1
Frozen WSI-MIL setup
Following standard weakly supervised MIL, each slide
s
s
is a bag of patch features
X
s
=
{
x
s
,
i
}
i
=
1
N
s
X_{s}=\{x_{s,i}\}_{i=1}^{N_{s}}
extracted by a frozen encoder, together with spatial coordinates
C
s
=
{
c
s
,
i
}
i
=
1
N
s
C_{s}=\{c_{s,i}\}_{i=1}^{N_{s}}
where
c
s
,
i
=
(
u
s
,
i
,
v
s
,
i
)
c_{s,i}=(u_{s,i},v_{s,i})
is the pixel location of patch
i
i
. We use UNI2-h
[
4
]
to extract
d
=
1536
d{=}1536
-dimensional features. The slide has a single label
y
s
∈
{
1
,
…
,
C
}
y_{s}\in\{1,\ldots,C\}
with no patch-level supervision.
Patch features are projected into a shared token space and processed by the MIL backbone (e.g., TransMIL with a learned
[CLS]
token through
L
L
transformer layers); the final representation maps to class logits
ℓ
s
∈
ℝ
C
\ell_{s}\in\mathbb{R}^{C}
. Full implementation and backbone details are provided in Appendix
L
.
Frozen backbone.
The backbone remains fully frozen during FOCI training; rationale losses update only the lightweight selection head (
∼
\sim
130K parameters, under 1% of the primary TransMIL pipeline). Joint training conflicts with the classification objective and collapses validation AUC by more than 15 points within two epochs (see Appendix
G.4
).
3.2
Output-consistent rationale selection
Given the frozen slide classifier
f
f
above, mapping a bag of tile features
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
to a class probability
p
p
for target class
y
y
, we seek a binary mask
z
∈
{
0
,
1
}
N
z\in\{0,1\}^{N}
with
‖
z
‖
0
=
K
\|z\|_{0}=K
satisfying two output-consistency conditions:
p
y
​
(
f
⁡
(
z
⊙
X
)
)
≥
τ
(sufficiency)
,
p
y
​
(
f
⁡
(
(
1
−
z
)
⊙
X
)
)
≤
β
(exclusion)
,
p_{y}\bigl(f(z\odot X)\bigr)\geq\tau\hskip 10.00002pt\text{(sufficiency)},\hskip 20.00003ptp_{y}\bigl(f((1-z)\odot X)\bigr)\leq\beta\hskip 10.00002pt\text{(exclusion)},
(1)
where
τ
,
β
\tau,\beta
are confidence thresholds. We call any such
K
K
-tile subset a
model-sufficient rationale
.
Pipeline preservation.
The frozen backbone
f
f
continues to produce the primary slide-level prediction unchanged. FOCI does not replace the full-bag forward pass, retrain the backbone, or require pathologist annotation; it learns a per-tile scoring head that partitions each slide into a keep set (candidate rationale) and a drop set (complement). During training, the keep, drop, and full-bag views pass through the same frozen backbone with separate loss terms; at test time, tiles are ranked by the selector score and evaluated under SRP. Figure
2
shows the architecture.
Figure 2
:
FOCI as a frozen rationale-readout probe. The frozen encoder maps WSI tiles to features
x
1
,
…
,
x
N
x_{1},\ldots,x_{N}
, and the frozen MIL backbone produces the primary full-bag prediction. Only the lightweight FOCI selector trains; keep/drop subsets are re-forwarded through the same frozen backbone for training and evaluation.
3.3
Rationale selection module
Given the token representations from Section
3.1
, a small MLP computes a scalar selection logit
a
s
,
i
=
MLP
sel
​
(
t
s
,
i
)
∈
ℝ
a_{s,i}=\text{MLP}_{\text{sel}}(t_{s,i})\in\mathbb{R}
for each token
t
s
,
i
t_{s,i}
. We consider two variants for turning these logits into selection decisions.
Soft gate (FOCI-Soft).
The first variant applies the Concrete (Gumbel–sigmoid) relaxation
[
39
,
40
]
. Sampling
ϵ
s
,
i
∼
Uniform
​
(
0
,
1
)
\epsilon_{s,i}\sim\text{Uniform}(0,1)
:
z
s
,
i
=
σ
⁡
(
a
s
,
i
+
log
⁡
ϵ
s
,
i
−
log
⁡
(
1
−
ϵ
s
,
i
)
T
)
,
z_{s,i}=\sigma\!\left(\frac{a_{s,i}+\log\epsilon_{s,i}-\log(1-\epsilon_{s,i})}{T}\right),
(2)
where
T
>
0
T>0
is temperature. The scores
z
s
,
i
∈
(
0
,
1
)
z_{s,i}\in(0,1)
approach binary values as
T
→
0
T\to 0
.
Hard top-
K
K
with straight-through (FOCI-STE).
FOCI-STE replaces the soft Concrete gate with an exactly
K
K
-sparse binary mask in the forward pass while routing the backward gradient through a sigmoid surrogate
[
36
]
, eliminating the soft-vs-hard cardinality mismatch between training and SRP evaluation. Although hard top-
K
K
fixes the forward-pass cardinality, we retain a small per-bag budget/scale regularizer (
λ
budget
=
5
×
10
−
3
\lambda_{\mathrm{budget}}=5\times 10^{-3}
) to stabilize selector scores near the rank-
K
K
boundary. FOCI-STE is one of two parameterizations of the same audit framework (the other being FOCI-Soft); the central object of study is whether the frozen classifier exhibits selection headroom under a consistent ranking, not the choice of gate parameterization. Full STE derivation, surrogate-gradient mechanics, and forward/backward analysis are in Appendix
J
.
Three-view inference.
Both variants produce the same three views of the slide, namely the original bag
X
full
=
X
s
X_{\text{full}}=X_{s}
, the keep bag
X
keep
=
z
s
⊙
X
s
X_{\text{keep}}=z_{s}\odot X_{s}
(or
m
s
⊙
X
s
m_{s}\odot X_{s}
for FOCI-STE), and the drop bag
X
drop
=
(
1
−
z
s
)
⊙
X
s
X_{\text{drop}}=(1-z_{s})\odot X_{s}
. In FOCI-Soft, all tokens stay in the sequence but non-selected patches are down-weighted by
z
s
z_{s}
, whereas in FOCI-STE the mask is binary. Each view passes through the frozen backbone to produce logits
ℓ
full
\ell_{\text{full}}
,
ℓ
keep
\ell_{\text{keep}}
, and
ℓ
drop
\ell_{\text{drop}}
.
3.4
Rationale-aware training objectives
In addition to slide-level accuracy, we design a training objective that explicitly shapes how the selector partitions tiles into a rationale subset within each bag. We compute the full-bag cross-entropy only as a preservation monitor since the full-bag forward pass bypasses the selector and the backbone is frozen. The selector itself is optimized only through losses on the keep/drop views, each enforcing a distinct property of the selection: (i)
sufficiency
, where the selected tiles alone support a high-confidence prediction; (ii)
exclusion
, where the remaining tiles do not support the true class; (iii)
spatial compactness
, where selected tiles form a coherent region on the slide rather than scattering across it; and (iv) a small
budget/scale regularizer
that controls selection mass in FOCI-Soft and stabilizes selector scores in FOCI-STE.
Let
p
y
​
(
ℓ
)
=
softmax
⁡
(
ℓ
)
​
[
y
s
]
p_{y}(\ell)=\mathrm{softmax}(\ell)[y_{s}]
denote the true-class probability. We first define one full-bag preservation monitor and four keep/drop selector losses:
ℒ
full
\displaystyle\mathcal{L}_{\text{full}}
=
CE
⁡
(
ℓ
full
,
y
s
)
,
\displaystyle=\mathrm{CE}(\ell_{\text{full}},\,y_{s}),
(3)
ℒ
suff
\displaystyle\mathcal{L}_{\text{suff}}
=
CE
⁡
(
ℓ
keep
,
y
s
)
,
\displaystyle=\mathrm{CE}(\ell_{\text{keep}},\,y_{s}),
(4)
ℒ
hinge
\displaystyle\mathcal{L}_{\text{hinge}}
=
max
⁡
(
τ
−
p
y
​
(
ℓ
keep
)
,
0
)
,
\displaystyle=\max\!\big(\tau-p_{y}(\ell_{\text{keep}}),\,0\big),
(5)
ℒ
excl
\displaystyle\mathcal{L}_{\text{excl}}
=
max
⁡
(
p
y
​
(
ℓ
drop
)
−
β
,
0
)
,
\displaystyle=\max\!\big(p_{y}(\ell_{\text{drop}})-\beta,\,0\big),
(6)
ℒ
contig
\displaystyle\mathcal{L}_{\text{contig}}
=
∑
i
z
s
,
i
​
∥
c
s
,
i
−
μ
s
∥
2
2
∑
i
z
s
,
i
,
\displaystyle=\frac{\sum_{i}z_{s,i}\,\lVert c_{s,i}-\mu_{s}\rVert_{2}^{2}}{\sum_{i}z_{s,i}},
(7)
where
μ
s
=
∑
i
z
s
,
i
​
c
s
,
i
/
∑
i
z
s
,
i
\mu_{s}=\sum_{i}z_{s,i}c_{s,i}/\sum_{i}z_{s,i}
is the selection-weighted centroid,
τ
∈
(
0
,
1
)
\tau\in(0,1)
is the target confidence for the keep bag, and
β
∈
(
0
,
1
)
\beta\in(0,1)
is the tolerance for the drop bag. We separate the keep-bag CE term (
ℒ
suff
\mathcal{L}_{\text{suff}}
) from the confidence hinge (
ℒ
hinge
\mathcal{L}_{\text{hinge}}
) because they receive different weights in the total loss.
Because the full-bag forward pass bypasses the selector and the backbone is frozen,
ℒ
full
\mathcal{L}_{\text{full}}
contributes no gradient to the selector parameters; we monitor it as a preservation check rather than as a selector training term. The selector objective excludes
ℒ
full
\mathcal{L}_{\text{full}}
and uses the keep/drop terms plus the budget regularizer:
ℒ
selector
=
λ
suff
​
ℒ
suff
+
λ
hinge
​
ℒ
hinge
+
λ
excl
​
ℒ
excl
+
λ
contig
​
ℒ
contig
+
λ
budget
​
ℒ
budget
.
\mathcal{L}_{\text{selector}}=\lambda_{\text{suff}}\,\mathcal{L}_{\text{suff}}+\lambda_{\text{hinge}}\,\mathcal{L}_{\text{hinge}}+\lambda_{\text{excl}}\,\mathcal{L}_{\text{excl}}+\lambda_{\text{contig}}\,\mathcal{L}_{\text{contig}}+\lambda_{\text{budget}}\,\mathcal{L}_{\text{budget}}.
(8)
where
ℒ
budget
\mathcal{L}_{\mathrm{budget}}
is a small per-bag budget/scale regularizer (
λ
budget
=
5
×
10
−
3
\lambda_{\mathrm{budget}}=5\times 10^{-3}
). Full details for
ℒ
budget
\mathcal{L}_{\mathrm{budget}}
, the FOCI-Soft entropy term, and the “sufficiency objective” shorthand are provided in Appendix
K
.
Contiguity caveat.
ℒ
contig
\mathcal{L}_{\mathrm{contig}}
is a small-weighted optimization stabilizer against scattered masks, not a clinical or morphological prior. Its ablation reduces training stability (Appendix
G.4
), so we interpret it as part of the selector parameterization rather than evidence that diagnostic tissue must be spatially contiguous.
3.5
Sequential Reveal Protocol and rationale metrics
Standard metrics such as AUC, accuracy, and F1 evaluate whether a model predicts the correct slide label, but they do not capture how much of the slide the model needed to see. Two models with identical AUC may differ in rationale compactness if one requires hundreds of tiles while the other needs only a handful.
To quantify this gap, the
Sequential Reveal Protocol (SRP)
ranks tiles by a per-tile score (
a
s
,
i
a_{s,i}
for FOCI, or the method-specific native/proxy ranking score in Appendix
C
) and reveals them in descending order; after each tile is added we record the true-class probability
p
y
​
(
K
)
p_{y}(K)
to trace a confidence–count K-curve. SRP is an insertion-style adaptation of perturbation-curve evaluation
[
41
]
for WSI-MIL, with three complementary operating-point summaries (MSK, Reach, AUKC) reported per slide. Cross-method SRP reveal curves are shown in Appendix
G.1
.
SRP metrics.
For each slide
s
s
, we summarize the
K
K
-curve
p
y
s
(
s
)
​
(
K
)
p_{y_{s}}^{(s)}(K)
with three metrics at operating confidence
κ
\kappa
. MSK and Reach use the threshold
κ
\kappa
:
MSK
s
​
(
κ
)
\displaystyle\mathrm{MSK}_{s}(\kappa)
=
min
⁡
{
K
≤
K
max
:
arg
⁡
max
c
​
p
c
(
s
)
​
(
K
)
=
y
s
∧
p
y
s
(
s
)
​
(
K
)
≥
κ
}
,
\displaystyle=\min\bigl\{K\leq K_{\max}\,:\,\arg\max_{c}p_{c}^{(s)}(K)=y_{s}\,\wedge\,p_{y_{s}}^{(s)}(K)\geq\kappa\bigr\},
(9)
Reach
⁡
(
κ
)
\displaystyle\mathrm{Reach}(\kappa)
=
|
S
test
|
−
1
​
∑
s
∈
S
test
𝟏
​
[
MSK
s
​
(
κ
)
​
exists
]
.
\displaystyle=|S_{\text{test}}|^{-1}\sum_{s\in S_{\text{test}}}\mathbf{1}\bigl[\mathrm{MSK}_{s}(\kappa)\text{ exists}\bigr].
(10)
AUKC is unthresholded. Let
K
s
,
j
K_{s,j}
denote the
j
j
-th reveal count evaluated for slide
s
s
, let
m
s
m_{s}
be the number of reveal steps, and let
ρ
s
,
j
=
K
s
,
j
/
N
s
real
\rho_{s,j}=K_{s,j}/N_{s}^{\mathrm{real}}
be the normalized reveal fraction, where
N
s
real
N_{s}^{\mathrm{real}}
is the unpadded number of candidate tiles. We compute AUKC as the trapezoidal area under the confidence curve, normalized by the maximum reveal fraction:
AUKC
\displaystyle\mathrm{AUKC}
=
|
S
test
|
−
1
​
∑
s
∈
S
test
1
ρ
s
,
m
s
​
∑
j
=
1
m
s
−
1
p
y
s
(
s
)
​
(
K
s
,
j
)
+
p
y
s
(
s
)
​
(
K
s
,
j
+
1
)
2
​
(
ρ
s
,
j
+
1
−
ρ
s
,
j
)
.
\displaystyle=|S_{\text{test}}|^{-1}\sum_{s\in S_{\text{test}}}\frac{1}{\rho_{s,m_{s}}}\sum_{j=1}^{m_{s}-1}\frac{p_{y_{s}}^{(s)}(K_{s,j})+p_{y_{s}}^{(s)}(K_{s,j+1})}{2}\bigl(\rho_{s,j+1}-\rho_{s,j}\bigr).
(11)
MSK
cond
\mathrm{MSK}_{\mathrm{cond}}
denotes the conditional mean over slides reaching
κ
\kappa
. Thus, AUKC summarizes the full reveal curve, while MSK and Reach depend on the operating threshold. The three metrics expose different failure modes: AUKC can be high while Reach is low (failure on hard slides) or MSK is high (inefficient compression). We report all three at
κ
=
0.9
\kappa=0.9
unless stated otherwise.
Selection Headroom Index (SHI).
A frozen MIL classifier already produces a tile ranking through its internal
attention or aggregation weights, which itself induces a
K
K
-curve. To quantify
how much further FOCI compresses the sufficient set relative to that internal
ranking, we define the
Selection Headroom Index
:
SHI
⁡
(
f
)
=
MSK
base
​
(
f
)
−
MSK
FOCI
​
(
f
)
MSK
base
​
(
f
)
+
ϵ
,
\mathrm{SHI}(f)=\frac{\mathrm{MSK}_{\mathrm{base}}(f)-\mathrm{MSK}_{\mathrm{FOCI}}(f)}{\mathrm{MSK}_{\mathrm{base}}(f)+\epsilon},
(12)
where
MSK
base
​
(
f
)
\mathrm{MSK}_{\mathrm{base}}(f)
is computed by ranking tiles with the
frozen backbone’s own attention or aggregation weights,
MSK
FOCI
​
(
f
)
\mathrm{MSK}_{\mathrm{FOCI}}(f)
uses a FOCI-trained selector attached to the
same frozen
f
f
, and
ϵ
\epsilon
is a small stabilizing constant. We read the
sign directly: positive SHI indicates that FOCI compresses the rationale
beyond what the backbone’s internal ranking already provides, near-zero SHI
indicates a selection-saturation regime where the backbone ranking is already near-minimal, and
negative SHI indicates that the external selector conflicts with the
backbone’s internal ranking enough to inflate the sufficient set. Unlike AUC,
which measures slide-level discrimination, SHI measures whether the frozen
decision can be compressed into a smaller sufficient subset, and is therefore
a property of the trained model and feature encoder rather than of
classification performance. We report SHI alongside MSK and AUKC in §
4
. For backbones without an explicit native tile score, SHI is computed relative to a documented proxy ranking (Appendix
C
) and measures improvement over the available backbone ranking, not a ranking-independent property. Our main SRP uses the ground-truth class to jointly assess confidence recovery and correctness on labeled test sets; an audit-time variant tracks the predicted class
y
^
=
arg
⁡
max
c
​
f
c
​
(
X
)
\hat{y}=\arg\max_{c}f_{c}(X)
instead of
y
y
, reported in Appendix
N
.
