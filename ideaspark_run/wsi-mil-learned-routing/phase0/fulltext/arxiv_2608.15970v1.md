# BagShift: Measuring How Patch Selection Changes the Evidence Seen by Whole-Slide MIL

paper_id: arxiv:2608.15970v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Weakly supervised computational pathology predicts from a sample of a whole-slide image (WSI), not from the slide itself. Attention MIL
(
Ilse et al. 2018
)
, large weakly supervised systems
(
Campanella et al. 2019
)
, and aggregators designed for pathology
(
Lu et al. 2021
;
Li et al. 2021
;
Shao et al. 2021
)
learn diagnoses at slide level from bags of patch embeddings. Foundation encoders improve the representation of each patch
(
Chen et al. 2024
;
Xu et al. 2024
;
Vorontsov et al. 2024
)
, but a separate selection rule still determines which tissue reaches the predictor.
Deployment can change that rule. A compute budget may thin patches across the slide, while a tissue mask or regional workflow may remove entire areas. These changes are often summarized by the number of retained patches. Count, however, says nothing about where those patches lie: 128 dispersed patches can span the tissue, whereas 128 neighboring patches can fit inside one region. The bags cost the same to process but may contain different diagnostic evidence.
The claim is not merely that broader coverage can help. Patch cardinality specifies computational cost, but not spatial coverage or the observation channel placed in front of MIL. It therefore cannot predict how the model will respond when that channel changes.
Existing evaluations leave this effect difficult to identify. Cohort shift benchmarks change the cases while holding bag construction fixed
(
Koh et al. 2021
)
; methods for selective examination learn a preferred selector
(
Tang et al. 2023
;
Neidlinger et al. 2026
;
Zhang et al. 2026
)
. A deployment analysis needs the complementary comparison: change the selector for the same slide and measure how the fixed predictor responds. This comparison separates selection from case mix and turns patch construction into an auditable part of the deployed model.
We introduce BagShift for this purpose. Each policy acts on the same slide, label, frozen features, and predictor; only the observed patch set changes. The resulting paired response curve reveals whether a model is sensitive to random thinning, a fixed budget, or localized coverage. Matched training controls then ask how much of that response can be reduced through exposure or loss weighting. When several localized observations are available, the same framework compares two inference rules: average their predictions, or unite their patches before one nonlinear MIL pass. Figure
1
shows this failure chain on one slide whose lesion annotation was withheld from model development: bags of equal size retain different focal evidence, produce different predictions, and reproduce the same retention ordering at the cohort level.
Figure 1:
Equal patch budgets can retain different focal evidence. (a) The same CAMELYON16 micrometastatic slide under reference, dispersed-128, and localized-128 selection; magenta marks annotated tumor and colored overlays mark retained patches. Both restricted bags contain 128 patches but retain one versus zero tumor-overlap patches. (b) Metastasis probability across five model seeds. (c) Tumor-retention frequency across 27 micrometastatic slides and ten selector draws. The deterministic case-selection rule is given in the supplement.
The experiments follow the resulting evidence chain. PANDA establishes the geometry gap at equal counts. CAMELYON16 uses lesion annotations withheld from model development to test whether the larger response coincides with lost focal evidence, whereas TCGA-to-CPTAC supplies a boundary case with a small response. A multi-image study at two hospitals provides a scope check for semantic selection. Finally, experiments with repeated views show that recovering coverage is insufficient once regional predictions have been pooled separately.
Our contributions are:
•
We formulate selection-policy shift as an intervention within each case and introduce paired policy response curves that isolate it from case mix.
•
Across three public WSI tasks, we show that equal patch counts can preserve unequal evidence. CAMELYON16 annotations withheld from model development connect the largest response to missed micrometastatic tissue and reveal a failure case for matched exposure under inherited slide labels.
•
We identify a practical consequence for repeated observations: union available patches before nonlinear MIL aggregation rather than averaging predictions from separate regions.

## Method

Let
S
i
S_{i}
denote an underlying slide. A reference extraction channel
A
0
A_{0}
produces a bag of frozen embeddings and coordinates, while an observation policy
p
p
exposes a nonempty subbag. For selector draw
ω
\omega
,
B
i
\displaystyle B_{i}
=
A
0
​
(
S
i
)
=
{
(
𝐱
i
​
j
,
𝐜
i
​
j
)
}
j
=
1
n
i
,
\displaystyle=A_{0}(S_{i})=\{(\mathbf{x}_{ij},\mathbf{c}_{ij})\}_{j=1}^{n_{i}},
(1)
B
i
p
,
ω
\displaystyle B_{i}^{p,\omega}
=
{
(
𝐱
i
​
j
,
𝐜
i
​
j
)
:
j
∈
I
p
(
B
i
;
ω
)
}
∼
q
p
(
⋅
∣
B
i
)
,
\displaystyle=\{(\mathbf{x}_{ij},\mathbf{c}_{ij}):j\in I_{p}(B_{i};\omega)\}\sim q_{p}(\cdot\mid B_{i}),
where
𝐱
i
​
j
∈
ℝ
d
\mathbf{x}_{ij}\in\mathbb{R}^{d}
,
𝐜
i
​
j
\mathbf{c}_{ij}
is its coordinate, and
∅
≠
I
p
​
(
B
i
,
ω
)
⊆
[
n
i
]
\varnothing\neq I_{p}(B_{i};\omega)\subseteq[n_{i}]
. We suppress
ω
\omega
when the particular draw is not material. Equation
1
isolates the selector as the intervention: the slide, label, and shared predictor remain fixed. Here a
policy
is a selection distribution, a
selector draw
is one realization, and the resulting subbag is the observed
view
. A policy may be exogenous and random, coordinate-dependent, or semantic, as in an ROI selected by a pathologist. The experiments use controlled exogenous and coordinate-dependent policies; model-dependent attention removal is only a supplement diagnostic.
For example, with budget
b
b
and anchor
a
∼
Unif
⁡
(
[
n
i
]
)
a\sim\mathrm{Unif}([n_{i}])
, the spatial policy is
I
sp
​
(
B
i
,
ω
)
=
arg
⁡
min
I
⊆
[
n
i
]
,
|
I
|
=
min
⁡
(
b
,
n
i
)
​
∑
j
∈
I
‖
𝐜
i
​
j
−
𝐜
i
​
a
‖
2
2
.
I_{\mathrm{sp}}(B_{i};\omega)=\underset{I\subseteq[n_{i}],\ |I|=\min(b,n_{i})}{\arg\min}\sum_{j\in I}\|\mathbf{c}_{ij}-\mathbf{c}_{ia}\|_{2}^{2}.
(2)
By contrast, the dispersed budget policy samples uniformly from all subsets of cardinality
min
⁡
(
b
,
n
i
)
\min(b,n_{i})
. Random retention first draws
ρ
∼
Unif
⁡
[
0.5
,
1
]
\rho\sim\mathrm{Unif}[0.5,1]
and keeps
⌈
ρ
​
n
i
⌉
\lceil\rho n_{i}\rceil
indices. The stripe stressor samples an axis and anchor, then keeps the
b
b
smallest absolute coordinate distances along that axis. All rules return at least one instance.
A classifier
f
θ
f_{\theta}
maps an observed bag to logits. Selection-policy shift occurs when the training mixture
π
tr
​
(
p
)
\pi_{\mathrm{tr}}(p)
and deployment mixture
π
te
​
(
p
)
\pi_{\mathrm{te}}(p)
differ while the underlying case is unchanged. This is a structured form of input shift: the selector can induce missing-not-at-random instances and change bag cardinality, coverage, or both. Ordinary i.i.d. augmentation covers it only when its augmentation distribution matches the relevant policy family.
More formally, the risk of a fixed policy and that of a policy mixture are
R
p
​
(
θ
)
\displaystyle R_{p}(\theta)
=
𝔼
(
S
,
y
)
𝔼
B
∼
A
0
​
(
S
)
𝔼
B
p
∼
q
p
(
⋅
∣
B
)
[
ℓ
(
f
θ
(
B
p
)
,
y
)
]
,
\displaystyle=\mathbb{E}_{(S,y)}\mathbb{E}_{B\sim A_{0}(S)}\mathbb{E}_{B^{p}\sim q_{p}(\cdot\mid B)}[\ell(f_{\theta}(B^{p}),y)],
(3)
R
π
​
(
θ
)
\displaystyle R_{\pi}(\theta)
=
∑
p
∈
𝒫
π
⁡
(
p
)
​
R
p
​
(
θ
)
.
\displaystyle=\sum_{p\in\mathcal{P}}\pi(p)R_{p}(\theta).
The risk for a fixed policy averages randomness in cases, reference extraction, and selectors; the mixture risk then averages those risks under a deployment mixture. Thus
π
tr
≠
π
te
\pi_{\mathrm{tr}}\neq\pi_{\mathrm{te}}
can change risk even when the case distribution and predictor are fixed. Equation
3
defines the population object; our evaluation below estimates metric response within each case.
For a metric
M
M
for which higher values are better, paired evaluation reports
Δ
M
​
(
p
)
=
M
⁡
(
p
0
)
−
M
⁡
(
p
)
,
\Delta_{M}(p)=M(p_{0})-M(p),
(4)
where
p
0
p_{0}
returns the reference bag. The same slides and matched selector draws are used across methods. We report the response curve rather than only a worst point because random thinning, fixed budgets, and localized coverage can produce different behavior. Degradation alone can be reduced by weakening the reference prediction. We therefore require a robustness claim to report both reference and restricted metric levels, and treat lower
Δ
M
\Delta_{M}
without level preservation as insufficient.
Our training family contains random retention with keep ratio in
[
0.5
,
1
]
[0.5,1]
, a uniformly sampled budget of at most 128 patches, and a spatial policy that keeps the 128 patches nearest a random observed coordinate. Evaluation adds fixed 75% and 50% retention. A stripe stressor keeps the 128 patches nearest a random line and tests whether findings are specific to a compact window. Spatial and stripe policies serve as reproducible stressors based on local coordinates.
