# Auditing Data Leakage in Whole-Slide Image Multimodal Benchmarks

paper_id: semanticscholar:986f804ec6a625c0d5af62c38cecdfbcf4b83488
tier: T2
source_used: html_arxiv
warning: none

## Intro

Figure 1:
Two-level data leakage in pathology vision-language
models. (a) Hierarchical organization of TCGA whole-slide
images. (b) Three partitioning regimes considered in this work.
(c) The evaluation-time shortcut induced by either form of
leakage.
Large labeled datasets have been critical to the success of
vision-language models (VLMs) in computational pathology,
enabling rapid progress on tasks such as whole-slide image (WSI)
captioning, visual question answering (VQA), and diagnostic
subtyping.
[
30
]
Recent studies routinely report state-of-the-art
performance on standard WSI benchmarks under nominally zero-shot
evaluation protocols, and these numbers are taken at face value
as evidence of genuine out-of-distribution generalization.
[
6
,
23
]
However, the training datasets behind these models are
constructed by aggressively scraping the same monolithic public repository: The Cancer Genome Atlas (TCGA), from which the
evaluation benchmarks are independently derived. The possibility that training and test data substantially overlap has received little systematic attention.
This overlap constitutes a fundamental methodological flaw driven by two distinct levels of leakage. At the patient level, evaluating on previously seen slides collapses zero-shot generalization into mere memorized retrieval. At the institutional level, shared Tissue Source Sites (TSS) enable models to exploit laboratory-specific batch effects (e.g., staining and scanner artifacts) as predictive shortcuts rather than learning genuine pathology. Both forms of contamination guarantee silent generalization failure when these systems are deployed in real-world, out-of-distribution clinical settings.
We present the first systematic audit of train-test
contamination across the public WSI vision-language ecosystem.
By tracing canonical TCGA case and slide barcodes across
instruction-tuning corpora and public evaluation benchmarks , we construct a cross-contamination matrix
that quantifies overlap at the slide, case, and institutional
levels. The results are striking: train-test overlap on
TCGA-derived benchmarks reaches
92.3
%
92.3\%
to
100
%
100\%
at the case
level, with near-complete institutional (Tissue Source Site)
overlap as well. WSI-VQA-test, one of the most widely cited
evaluation sets, shares
100
%
100\%
of its cases with
WSI-Bench-train. Figure
1
illustrates the
hierarchical structure that gives rise to this contamination
and the three partitioning regimes we consider.
In summary, our contributions are:
1.
A two-level taxonomy of data leakage specific to WSI
vision-language modeling, separating patient-level from
institutional (TSS-level) contamination, together with a
reproducible audit pipeline operating on canonical TCGA case,
slide, and TSS identifiers.
2.
Empirical evidence that both forms of leakage are
linearly encoded in the foundation-model feature space, that they
produce a measurable in-benchmark accuracy gap on a published
checkpoint, and that this pattern reproduces in a cross-paper
meta-analysis spanning multiple published WSI VLMs.
3.
Methodological guidelines, strict slide-, patient-, and
TSS-level deduplication, mandatory disclosure of training-test
samples overlap at these levels, and the adoption of
independently curated multi-center holdout sets as
preconditions for credible progress claims in WSI VQA.

## Method

Unlike natural image benchmarks, where data leakage
typically manifests as exact image duplication,
whole-slide images (WSIs) admit a hierarchical form of
contamination. This section first describes the
architectural paradigm of WSI VLMs that motivates
auditing at the encoder feature level, then formalizes
the hierarchical contamination structure, defines two
levels of leakage, and specifies the metrics used in our
audit.
3.1
The Offline-Encoder Paradigm of WSI VLMs
A defining characteristic of the WSI VLM ecosystem is
that visual representation learning and instruction
tuning are decoupled into two strictly sequential stages,
following the LLaVA-style
recipe
[
24
,
22
]
. In Stage 1,
each WSI is processed once through a pretrained visual
encoder to produce a fixed slide-level or patch-bag
representation. In Stage 2,
a lightweight projector and a large language model are
trained on these cached features paired with
instruction-following text. The visual encoder itself
remains frozen throughout instruction tuning.
Within this universal paradigm, current WSI VLMs differ
in how their frozen encoder is obtained, and we
distinguish two categories. The first one adopts an
off-the-shelf pathology foundation model without further
modification. Representative examples include
SlideChat
[
7
]
, which composes the
patch-level encoder CONCH
[
26
]
with a
LongNet-based slide-level
encoder
[
11
]
, and
WSI-LLaVA
[
23
]
, which uses a
dual-scale patch and slide encoder built on pretrained
components. The second one pretrains a pathology-domain
CLIP variant specifically for the VLM. Representative
examples include Quilt-LLaVA
[
31
]
, which uses
Quilt-CLIP pretrained on
Quilt-1M
[
18
]
, and PathGen-LLaVA, which uses
PathGen-CLIP-L pretrained on
PathGen-1.6M
[
32
]
. The two categories
differ in the provenance and supervision of their
encoder, but they are identical in one respect that
matters for our audit: in both cases, the encoder is
fixed before instruction tuning begins and is not
updated during it.
This shared design is not a stylistic choice but a
computational necessity. A single diagnostic WSI
typically contains tens of thousands of
224
×
224
224\times 224
patches, so end-to-end backpropagation through the
encoder during instruction tuning is intractable at
scale. As a direct consequence, the visual
representation that a WSI VLM operates on is fixed by
its choice of encoder. Any patient or institutional
signal that the encoder embeds into the feature space
becomes a permanent input to the projector and the LLM.
The downstream parameters can only reweight what the
encoder has already encoded; they cannot remove a
confounder that is already present. This observation
motivates the auditing strategy adopted in
Section
4.2
, where we probe
representative encoders from both categories. Probing the frozen encoder’s feature space is methodologically
equivalent to probing the visual input of every VLM
built on that encoder, while avoiding the confounds
introduced by downstream projector and LLM hidden
states.
3.2
Hierarchical Structure and Two Levels of
Leakage
We begin with the WSI data hierarchy. Every diagnostic
WSI in the TCGA repository is identified by a barcode
encoding a three-level nesting
[
29
]
:
TCGA-BH
⏟
TSS
​
-
​
A0BS
⏟
Case
​
-
​
01Z-00-DX1
⏟
Slide
⟶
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
N
}
Patches
.
\underbrace{\texttt{TCGA-BH}}_{\text{TSS}}\texttt{-}\underbrace{\texttt{A0BS}}_{\text{Case}}\texttt{-}\underbrace{\texttt{01Z-00-DX1}}_{\text{Slide}}\;\longrightarrow\;\{\,p_{1},p_{2},\ldots,p_{N}\,\}_{\text{Patches}}.
(1)
First, the Tissue Source Site (TSS) identifies the
contributing institution. Second, the case identifier
maps one-to-one to a patient. Third, the slide suffix
(DX1, DX2,
…
\ldots
) distinguishes tissue sections taken
from the same case. We write
case
⁡
(
s
)
\mathrm{case}(s)
for the
case to which slide
s
s
belongs and
tss
⁡
(
c
)
\mathrm{tss}(c)
for the TSS to which case
c
c
belongs. Sibling slides from a
single case share patient phenotype, staining batch, and
scanner calibration, while cases from a single TSS share
laboratory-level staining and scanning signatures.
Given a training dataset
𝒟
train
\mathcal{D}_{\mathrm{train}}
and an evaluation benchmark
𝒟
test
\mathcal{D}_{\mathrm{test}}
, each consisting of a set
of slides, we define two contamination conditions. First,
a test slide
s
∈
𝒟
test
s\in\mathcal{D}_{\mathrm{test}}
is
patient-leaked if there exists a training slide
s
′
∈
𝒟
train
s^{\prime}\in\mathcal{D}_{\mathrm{train}}
drawn from the same
case:
ℒ
patient
=
{
s
∈
𝒟
test
∣
∃
s
′
∈
𝒟
train
:
case
(
s
)
=
case
(
s
′
)
}
.
\begin{split}\mathcal{L}_{\mathrm{patient}}&=\bigl\{\,s\in\mathcal{D}_{\mathrm{test}}\mid\exists\,s^{\prime}\in\mathcal{D}_{\mathrm{train}}:\\
&\qquad\mathrm{case}(s)=\mathrm{case}(s^{\prime})\,\bigr\}.\end{split}
(2)
Second, a test slide is institution-leaked if it
is not patient-leaked but shares a TSS with some training
slide:
ℒ
TSS
=
{
s
∈
𝒟
test
∖
ℒ
patient
∣
∃
s
′
∈
𝒟
train
:
tss
(
case
(
s
)
)
=
tss
(
case
(
s
′
)
)
}
.
\begin{split}\mathcal{L}_{\mathrm{TSS}}&=\bigl\{\,s\in\mathcal{D}_{\mathrm{test}}\setminus\mathcal{L}_{\mathrm{patient}}\mid\exists\,s^{\prime}\in\mathcal{D}_{\mathrm{train}}:\\
&\qquad\mathrm{tss}\bigl(\mathrm{case}(s)\bigr)=\mathrm{tss}\bigl(\mathrm{case}(s^{\prime})\bigr)\,\bigr\}.\end{split}
(3)
A test slide belonging to neither set is
audit-clean. The three sets partition the test
benchmark exhaustively,
𝒟
test
=
ℒ
patient
∪
ℒ
TSS
∪
𝒟
clean
,
\mathcal{D}_{\mathrm{test}}\;=\;\mathcal{L}_{\mathrm{patient}}\;\cup\;\mathcal{L}_{\mathrm{TSS}}\;\cup\;\mathcal{D}_{\mathrm{clean}},\qquad
(4)
and a benchmark qualifies as a valid zero-shot evaluation
only when
𝒟
clean
=
𝒟
test
\mathcal{D}_{\mathrm{clean}}=\mathcal{D}_{\mathrm{test}}
. To quantify contamination,
we report the case-level and TSS-level overlap ratios,
ρ
case
=
|
𝒞
test
∩
𝒞
train
|
|
𝒞
test
|
,
ρ
TSS
=
|
𝒯
test
∩
𝒯
train
|
|
𝒯
test
|
,
\rho_{\mathrm{case}}\;=\;\frac{|\,\mathcal{C}_{\mathrm{test}}\cap\mathcal{C}_{\mathrm{train}}\,|}{|\,\mathcal{C}_{\mathrm{test}}\,|}\;,\\
\rho_{\mathrm{TSS}}\;=\;\frac{|\,\mathcal{T}_{\mathrm{test}}\cap\mathcal{T}_{\mathrm{train}}\,|}{|\,\mathcal{T}_{\mathrm{test}}\,|},
(5)
where
𝒞
\mathcal{C}
and
𝒯
\mathcal{T}
denote the sets of
cases and TSSs underlying the corresponding slide
collections. A benchmark with
ρ
case
=
1
\rho_{\mathrm{case}}=1
has been entirely subsumed at the patient level, whereas
ρ
TSS
=
1
\rho_{\mathrm{TSS}}=1
indicates that no institutional generlizationablity remains.
Two scope clarifications are in order. First, we restrict
this audit to the instruction-tuning stage of the VLM
pipeline, where structured TCGA metadata renders
ρ
case
\rho_{\mathrm{case}}
and
ρ
TSS
\rho_{\mathrm{TSS}}
computable via Eq. (
5
). Upstream leakage
through the visual encoder’s pretraining corpus is
acknowledged but falls outside our scope, since such
corpora are typically not publicly available. Second, we exclude
ROI-level and tile-level datasets such as
OpenPath
[
17
]
and
Quilt-1M
[
18
]
, which lack canonical patient or slide identifiers and for which the functions
case
⁡
(
⋅
)
\mathrm{case}(\cdot)
and
tss
⁡
(
⋅
)
\mathrm{tss}(\cdot)
are
undefined. The structural reason such high overlap arises
in WSI corpora is that TCGA is the only public repository
satisfying the prerequisites for multimodal instruction
tuning, which forces all major training dataset and
benchmarks to draw from the same pool.
