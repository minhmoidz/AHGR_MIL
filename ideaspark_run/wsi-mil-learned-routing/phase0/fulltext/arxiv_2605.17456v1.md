# GCE-MIL: Faithful and Recoverable Evidence for Multiple Instance Learning in Whole-Slide Imaging

paper_id: arxiv:2605.17456v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Whole-slide images contain thousands of patches, diagnostically relevant tissue is sparse, and training supervision is usually available only at the slide level.
Multiple instance learning (MIL) is therefore the standard modeling choice: a slide is treated as a bag of patches, and a bag-level predictor is trained from slide labels
(
Ilse et al., 2018
;
Lu et al., 2021
;
Shao et al., 2021
)
.
The same models are often asked to provide evidence by visualizing attention weights or instance scores.
This reuse is convenient, but it leaves a clinical question unresolved: which patches actually support the prediction under intervention?
Current WSI MIL methods mainly improve the predictor.
ABMIL introduces gated attention pooling
(
Ilse et al., 2018
)
; CLAM adds clustering-constrained attention
(
Lu et al., 2021
)
; TransMIL models inter-instance correlation with transformers
(
Shao et al., 2021
)
; DSMIL, DTFD-MIL, IBMIL, MHIM-MIL, CAMIL, and HDMIL improve aggregation, regularization, context, or efficiency
(
Li et al., 2021
;
Zhang et al., 2022
;
Lin et al., 2023
;
Tang et al., 2023
;
Fourkioti et al., 2024
;
Dong et al., 2025
)
.
Attention-regularized variants such as ACMIL, AEM, and ASMIL stabilize or deconcentrate attention maps
(
Zhang et al., 2024
;
Zhang et al., 2025
;
Ye et al., 2026
)
.
All these methods, however, share an implicit assumption that classification accuracy is the optimization target and that attention or score rankings are an interpretable byproduct.
This conflates two distinct goals: predicting correctly and learning correct evidence.
The failure is not simply that attention chooses the wrong number of patches; in the BRACS diagnostic, WSI evidence is often structurally non-unique.
Table
1
reports a recursive BRACS diagnostic using an ABMIL teacher.
For
k
=
8
k=8
, sufficient-prefix search finds
2.2302
2.2302
disjoint sufficient subsets per slide on average, and
72.67
%
72.67\%
of validation slides admit at least two such subsets.
Attention top-
k
k
also finds multiple candidate subsets, but its keep-only drop remains higher (
0.0766
0.0766
at
k
=
8
k=8
), while random top-
k
k
almost never finds reusable evidence.
Multiple tissue regions can therefore each preserve the same slide-level decision, while a single softmax ranking collapses them into one list.
This BRACS diagnostic motivates the S/N/R framework, which is then evaluated across the full nine-dataset benchmark.
Figure
1
summarizes the resulting S/N/R tension.
Table 1
:
Minimal sufficient subset analysis on BRACS validation slides using an ABMIL teacher.
A subset is sufficient if it preserves the full-bag predicted class and has probability drop at most
0.05
0.05
.
k
k
Policy
Subsets/slide
↑
\uparrow
Slides
≥
2
\geq 2
(%)
↑
\uparrow
Slides
≥
3
\geq 3
(%)
↑
\uparrow
Keep-only drop
↓
\downarrow
Remove-union-1
↑
\uparrow
Remove-union-2
↑
\uparrow
Remove-union-3
↑
\uparrow
8
Sufficient-prefix
2.2302
±
\pm
0.2635
72.67
±
\pm
13.28
50.35
±
\pm
13.16
0.0183
±
\pm
0.0019
0.0806
±
\pm
0.0361
0.0685
±
\pm
0.0200
0.0588
±
\pm
0.0102
8
Attention top-
k
k
2.1031
±
\pm
0.2113
70.89
±
\pm
9.30
39.43
±
\pm
12.08
0.0766
±
\pm
0.0180
0.1134
±
\pm
0.0294
0.1163
±
\pm
0.0256
0.1252
±
\pm
0.0270
8
Random top-
k
k
0.0688
±
\pm
0.0411
0.38
±
\pm
0.47
0.00
±
\pm
0.00
0.1763
±
\pm
0.0198
0.0000
±
\pm
0.0000
0.0000
±
\pm
0.0001
0.0000
±
\pm
0.0001
16
Sufficient-prefix
1.7295
±
\pm
0.2188
51.07
±
\pm
10.66
21.88
±
\pm
11.42
0.0162
±
\pm
0.0025
0.1086
±
\pm
0.0343
0.1014
±
\pm
0.0323
0.0862
±
\pm
0.0200
16
Attention top-
k
k
1.9251
±
\pm
0.1473
59.89
±
\pm
5.94
32.62
±
\pm
8.98
0.0595
±
\pm
0.0199
0.0823
±
\pm
0.0294
0.0963
±
\pm
0.0309
0.1002
±
\pm
0.0280
16
Random top-
k
k
0.1054
±
\pm
0.0459
1.34
±
\pm
0.99
0.00
±
\pm
0.00
0.1728
±
\pm
0.0345
0.0001
±
\pm
0.0001
0.0003
±
\pm
0.0003
0.0003
±
\pm
0.0003
32
Sufficient-prefix
1.3682
±
\pm
0.0675
29.00
±
\pm
5.34
7.83
±
\pm
1.54
0.0113
±
\pm
0.0016
0.1085
±
\pm
0.0261
0.0779
±
\pm
0.0094
0.0687
±
\pm
0.0203
32
Attention top-
k
k
1.2785
±
\pm
0.0536
22.70
±
\pm
4.27
5.15
±
\pm
1.75
0.0877
±
\pm
0.0225
0.1260
±
\pm
0.0343
0.1371
±
\pm
0.0337
0.1358
±
\pm
0.0318
32
Random top-
k
k
0.2156
±
\pm
0.0173
2.86
±
\pm
1.20
0.00
±
\pm
0.00
0.1335
±
\pm
0.0093
0.0001
±
\pm
0.0002
0.0001
±
\pm
0.0002
0.0001
±
\pm
0.0002
Figure 1
:
Three evidence failures in classification-optimized MIL.
(Left) Attention top-
k
k
achieves only
0.640
0.640
keep-only Macro-F1 vs. GCE
0.722
0.722
: attention is not sufficient evidence.
(Middle) The continuous selector becomes bimodal during training, enabling discretization with C-D gap
0.004
0.004
.
(Right) Adding GCE preserves
0.99
×
0.99\times
full-bag performance across backbones.
Evidence quality is formalized through three model-relative criteria.
Sufficiency
asks whether the selected subset alone preserves the prediction;
Necessity
asks whether removing the subset degrades the prediction;
Recoverability
asks whether the continuous selector learned during training yields a faithful discrete subset at inference.
GCE-MIL targets these criteria directly with a semantic anchor bank, a continuous selector trained through exact noisy-OR coverage, and threshold-plus-greedy recovery.
It is a wrapper rather than a replacement backbone: the host MIL architecture remains unchanged, and the evidence gate is injected as attention-logit bias, feature reweighting, or a hybrid according to the host aggregation type.
The paper makes four contributions:
•
A formalization of MIL evidence quality through Sufficiency, Necessity, and Recoverability, with supporting theoretical notes on independence, recoverability, and coverage in Appendix
B
.
•
A BRACS minimal-subset diagnostic showing evidence non-uniqueness in validation slides, motivating evidence selection beyond a single attention ranking.
•
GCE-MIL, a plug-in wrapper that combines semantic grounding, noisy-OR coverage, and discrete recovery through attention-bias, feature-reweighting, and hybrid injection modes.
•
An evaluation across
9
9
backbones and
9
9
datasets, covering prediction metrics, intervention diagnostics, localization, stability, ablations, and computational cost.

## Method

4.1
Overview
GCE-MIL is a plug-in wrapper that adds evidence optimization to any existing MIL backbone
f
θ
f_{\theta}
without modifying its architecture.
The wrapper introduces three components, each targeting one of the S/N/R criteria identified in Section
3
(Figure
2
):
•
A
semantic anchor bank
that grounds patch selection in pathology-specific concepts, addressing Necessity
(P2)
by tying evidence to diagnostic structures rather than arbitrary attention scores.
•
A
continuous selector with noisy-OR coverage
that produces soft gates
π
∈
[
0
,
1
]
N
\pi\in[0,1]^{N}
, addressing Sufficiency
(P1)
by modeling multi-source evidence coverage across diagnostic concepts.
•
A
discrete recovery
procedure that converts
π
\pi
into an inference-time subset using the same submodular coverage utility, addressing Recoverability
(P3)
by keeping the discrete evidence close to the continuous selector.
The backbone
f
θ
f_{\theta}
remains structurally unchanged—GCE only adds a soft evidence mask that modulates the backbone’s inputs.
The gate
π
\pi
is injected according to the backbone’s aggregation type: as an attention-logit bias
α
i
←
α
i
+
log
⁡
π
i
\alpha_{i}\leftarrow\alpha_{i}+\log\pi_{i}
for attention-based backbones (ABMIL, CLAM-SB, IBMIL), as feature reweighting
h
i
←
π
i
⋅
h
i
h_{i}\leftarrow\pi_{i}\cdot h_{i}
for token-based backbones (TransMIL, DTFD-MIL, HDMIL, CAMIL), or as a hybrid of both for multi-path backbones (DSMIL, MHIM-MIL).
This injection preserves the host backbone’s scoring head while giving GCE a consistent interface for evidence evaluation.
Figure 2
:
GCE-MIL architecture.
The framework wraps existing MIL backbones with three components: (1) low-rank adapter and semantic bridge for anchor grounding (drives Necessity via concept coverage), (2) continuous selector with exact noisy-OR coverage (drives Sufficiency via multi-source evidence), (3) threshold-plus-repair discrete recovery (drives Recoverability via the same marginal coverage objective).
The host backbone remains unchanged, making GCE a plug-in wrapper.
4.2
Semantic Anchor Grounding
GCE-MIL grounds evidence selection in domain-specific semantic concepts rather than learning selection from classification gradients alone.
Diagnostically relevant structures—tumor nests, stromal reactions, necrosis, mitotic figures—have well-defined morphological descriptions that can serve as selection anchors, enabling the selector to distinguish diagnostically informative patches from visually salient but irrelevant ones.
GCE-MIL uses
M
=
8
M=8
semantic anchors defined as frozen text embeddings from TITAN
(
Ding et al., 2025
)
, a pathology vision-language model.
The anchor prompts are task-specific morphology descriptions chosen before training from disease and histology priors, without validation-set tuning or patch-level concept labels.
Examples include “gland formation,” “nuclear pleomorphism,” “mitotic activity,” and “necrotic tumor cells”; Appendix Table
21
records the prompt categories used for each dataset family.
The text embeddings are computed once and fixed during training, and only the adapter, bridge, selector, and host MIL parameters are learned.
Each patch embedding passes through a low-rank residual adapter
e
i
=
norm
⁡
(
(
I
+
U
​
V
⊤
)
​
h
i
)
e_{i}=\mathrm{norm}((I+UV^{\top})h_{i})
, where
U
,
V
∈
ℝ
d
×
r
U,V\in\mathbb{R}^{d\times r}
(
r
=
32
r=32
) are initialized near zero.
A separate bridge
B
⁡
(
⋅
)
B(\cdot)
maps raw features into the anchor space.
The patch-anchor response is:
r
i
​
m
=
σ
⁡
(
γ
⁡
(
cos
⁡
(
B
⁡
(
h
i
)
,
a
m
)
−
δ
)
)
,
r_{im}=\sigma\left(\gamma(\cos(B(h_{i}),a_{m})-\delta)\right),
(2)
where
a
m
a_{m}
is the frozen anchor embedding,
γ
=
8.0
\gamma=8.0
sharpens the response, and
δ
=
0.15
\delta=0.15
suppresses weak matches.
Disease-specific anchors improve over generic prompts in Table
18
, lowering the C-D gap from
0.015
0.015
to
0.010
0.010
and raising complement degradation from
0.210
0.210
to
0.290
0.290
.
Random and shuffled prompts remain close to no grounding, while generic prompts, disease-specific prompts, and constrained TITAN grounding improve in order; this pattern suggests that the gain is not only an effect of adding selector capacity.
The full TITAN anchor configuration with the constrained bridge further reaches
0.004
0.004
C-D gap and
0.412
0.412
complement degradation.
4.3
Continuous Selector and Noisy-OR Coverage
Given the anchor responses
{
r
i
​
m
}
\{r_{im}\}
, the continuous selector determines which patches to include in the evidence subset.
For each patch, a small MLP receives the adapted embedding
e
i
e_{i}
and spatial coordinates
c
i
c_{i}
, and outputs a scalar score
s
i
s_{i}
.
The inclusion gate is computed as:
π
i
=
σ
⁡
(
s
i
−
ν
x
T
)
,
\pi_{i}=\sigma\left(\frac{s_{i}-\nu_{x}}{T}\right),
(3)
where
ν
x
=
0
\nu_{x}=0
is a centering constant and
T
T
is a temperature that is annealed from
1.0
1.0
to
0.4
0.4
during training.
This annealing gradually pushes the gate distribution toward a bimodal regime (Figure
1
, middle panel), making the continuous selector increasingly discrete-like and facilitating recovery at inference time.
Why noisy-OR for coverage?
The S/N/R criteria impose specific requirements on how per-patch anchor responses are aggregated into coverage.
Mean pooling conflates “many weak responses” with “one strong response,” violating coverage semantics.
Attention pooling reintroduces softmax concentration.
Noisy-OR provides the right inductive bias: for anchor
m
m
, coverage under continuous gates
π
\pi
is
v
m
​
(
π
)
=
1
−
∏
i
(
1
−
π
i
​
r
i
​
m
)
.
v_{m}(\pi)=1-\prod_{i}(1-\pi_{i}r_{im}).
(4)
This models each patch as an independent evidence channel with diminishing marginal returns.
The class-level utility aggregates coverage across anchors:
U
c
​
(
π
)
=
∑
m
α
c
​
m
​
v
m
​
(
π
)
,
α
c
​
m
≥
0
,
U_{c}(\pi)=\sum_{m}\alpha_{cm}v_{m}(\pi),\qquad\alpha_{cm}\geq 0,
(5)
where
α
c
​
m
\alpha_{cm}
are learnable class-anchor weights.
Crucially, noisy-OR provides closed-form marginals for greedy repair:
∂
U
c
/
∂
π
i
=
∑
m
α
c
​
m
​
r
i
​
m
​
∏
j
≠
i
(
1
−
π
j
​
r
j
​
m
)
\partial U_{c}/\partial\pi_{i}=\sum_{m}\alpha_{cm}r_{im}\prod_{j\neq i}(1-\pi_{j}r_{jm})
.
The marginal gain decreases as more patches are selected, which is the diminishing-returns property needed for Necessity.
Appendix
B
gives the corresponding modeling interpretation, including S/N/R independence, a gate-margin recoverability bound, conditional coverage bounds, and a Cox risk-pathway view.
Proposition 1
(Submodularity of Noisy-OR Coverage)
.
For fixed anchor responses
r
i
​
m
r_{im}
and class weights
α
c
​
m
≥
0
\alpha_{cm}\geq 0
, the utility
U
c
​
(
S
)
=
∑
m
α
c
​
m
​
[
1
−
∏
i
∈
S
(
1
−
r
i
​
m
)
]
U_{c}(S)=\sum_{m}\alpha_{cm}[1-\prod_{i\in S}(1-r_{im})]
is monotone submodular in
S
S
.
Proof.
For
S
⊆
T
S\subseteq T
and
i
∉
T
i\notin T
, the marginal gain is
Δ
m
​
(
i
|
S
)
=
r
i
​
m
​
∏
j
∈
S
(
1
−
r
j
​
m
)
≥
r
i
​
m
​
∏
j
∈
T
(
1
−
r
j
​
m
)
=
Δ
m
​
(
i
|
T
)
\Delta_{m}(i|S)=r_{im}\prod_{j\in S}(1-r_{jm})\geq r_{im}\prod_{j\in T}(1-r_{jm})=\Delta_{m}(i|T)
, since
S
⊆
T
S\subseteq T
implies the product over
S
S
is at least as large.
Summing over
m
m
with
α
c
​
m
≥
0
\alpha_{cm}\geq 0
preserves the inequality.
∎
This submodularity justifies greedy marginal repair at the coverage-utility level: under the standard cardinality-limited coverage setting, greedy selection attains the usual
(
1
−
1
/
e
)
(1-1/e)
approximation
(
Nemhauser et al., 1978
)
; Appendix
B
gives the curvature-aware refinement.
The implemented repair additionally checks threshold recovery and prediction sufficiency, so the claim is a coverage-property statement rather than a global optimality statement about the classifier.
4.4
Training Objective and Discrete Recovery
GCE-MIL trains the host backbone and selector jointly with a composite loss:
ℒ
=
ℒ
task
+
λ
b
​
ℒ
budget
+
λ
g
​
ℒ
ground
,
\mathcal{L}=\mathcal{L}_{\mathrm{task}}+\lambda_{b}\mathcal{L}_{\mathrm{budget}}+\lambda_{g}\mathcal{L}_{\mathrm{ground}},
(6)
where each term targets a specific S/N/R criterion.
ℒ
task
\mathcal{L}_{\mathrm{task}}
is the unmodified backbone loss (cross-entropy for classification, Cox partial likelihood for survival), preserving the host model’s predictive capacity.
ℒ
budget
=
ReLU
⁡
(
𝔼
⁡
[
π
]
−
ρ
)
2
\mathcal{L}_{\mathrm{budget}}=\operatorname{ReLU}(\mathbb{E}[\pi]-\rho)^{2}
enforces sparsity, driving
Sufficiency
by requiring the selector to preserve the prediction with a compact subset.
The reported benchmark uses the operating evidence budget
ρ
=
0.05
\rho=0.05
, selected by the validation sweep in Appendix Table
16
; larger budgets are reported as sensitivity points rather than mixed into the main tables.
ℒ
ground
\mathcal{L}_{\mathrm{ground}}
aligns
π
\pi
with noisy-OR anchor responses, driving
Necessity
by ensuring selected patches are grounded in diagnostic concepts rather than arbitrary features.
Recoverability is enforced by temperature annealing and the threshold-plus-repair procedure, which make the learned continuous gate compatible with discrete evidence extraction at inference.
The weights
λ
b
=
0.1
\lambda_{b}=0.1
and
λ
g
=
0.5
\lambda_{g}=0.5
define the reported cross-dataset setting and are kept fixed across datasets and backbones after selection on BRACS validation folds.
Table
3
validates each component’s contribution: adding budget control reduces the C-D gap from
0.055
0.055
to
0.011
0.011
; adding grounding increases complement degradation from
0.318
0.318
to
0.403
0.403
; the full pipeline reaches
0.004
0.004
gap and
0.412
0.412
degradation.
Discrete recovery at inference.
At test time, GCE-MIL converts the continuous selector into a discrete evidence subset via threshold-plus-repair (Algorithm
1
).
The initial subset
S
0
=
{
i
:
π
i
>
0.5
}
S_{0}=\{i:\pi_{i}>0.5\}
is obtained by thresholding; if empty, the top-
1
1
patch is used as a fallback.
Greedy repair then adds patches in decreasing order of marginal coverage gain until the coverage target
c
=
0.95
c=0.95
is met.
Because the coverage utility is monotone submodular (Proposition
1
), this greedy procedure has a principled diminishing-returns objective rather than an unrelated post-hoc ranking.
The pseudocode is provided in Appendix
C
.
Proposition 2
(Greedy recovery scope)
.
Let
π
∈
[
0
,
1
]
N
\pi\in[0,1]^{N}
be the continuous selector,
S
0
=
{
i
:
π
i
>
0.5
}
S_{0}=\{i:\pi_{i}>0.5\}
be the thresholded subset, and
S
∗
S^{*}
be the output of Algorithm
1
with coverage target
c
c
.
Then the following statements hold:
1.
If the loop terminates by satisfying the coverage condition, then
min
m
⁡
v
m
​
(
𝟏
S
∗
)
≥
c
\min_{m}v_{m}(\mathbf{1}_{S^{*}})\geq c
by construction.
2.
Each added patch maximizes the exact one-step marginal gain of the noisy-OR utility used during training.
3.
If repair is restricted to a fixed-size shortlist and evaluated only as coverage maximization, the greedy part inherits the standard
(
1
−
1
/
e
)
(1-1/e)
approximation to the best shortlist subset of that size.
These are coverage-level properties; they do not assert global optimality of the host classifier under arbitrary interventions.
Proof sketch.
The first claim follows directly from the termination condition.
The second follows because Algorithm
1
ranks candidates by
∂
U
c
/
∂
π
i
\partial U_{c}/\partial\pi_{i}
computed from the noisy-OR utility.
The third follows from standard greedy analysis for monotone submodular maximization under a cardinality budget
(
Nemhauser et al., 1978
)
; prediction sufficiency is then checked empirically by the intervention diagnostics rather than assumed by the theorem.
∎
