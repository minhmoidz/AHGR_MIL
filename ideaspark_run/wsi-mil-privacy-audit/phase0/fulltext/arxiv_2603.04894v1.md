# Differentially Private Multimodal In-Context Learning

paper_id: arxiv:2603.04894v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

In-context learning (ICL) enables vision-language models to adapt to new tasks by conditioning on demonstration examples at inference time, without finetuning
(
Brown et al., 2020
;
Dong et al., 2022
)
. This allows organizations to customize models using their own data directly. However, when that data contains private information, ICL poses serious
privacy risks. Models can memorize and leak content from demonstrations
through attacks such as membership inference, data extraction, and
prompt leaking
(
Wen et al., 2024
;
Duan et al., 2024
;
Hou et al., 2025
)
Consider a tax preparation service using a VLM to process client documents. Each image contains Social Security numbers, addresses, and income data that VLMs can extract through OCR
(
Liu et al., 2024
)
. An adversary with black-box access could query for this information directly or perform membership inference to determine whether a specific client’s data was used. Images also leak information through visual content as models can infer geolocation from scene details
(
Mendes et al., 2024
)
, extract private attributes from environmental cues
(
Tömekçe et al., 2024
)
, and
reveal biometric characteristics despite anonymization
(
Caldarella et al., 2024
;
Kim et al., 2025
)
.
Differential privacy (DP) provides formal guarantees that limit what an adversary can infer about any individual in the
dataset
(
Dwork et al., 2006
)
. Recent work has applied DP to text-based in-context learning by generating private synthetic demonstrations
(
Panda et al., 2023
;
Tang et al., 2023
)
, aggregating outputs across disjoint exemplar sets
(
Wu et al., 2023
;
Duan et al., 2024
)
, applying local differential privacy to labels
(
Zheng et al., 2024
)
, leveraging auxiliary public data
(
Joo et al., 2025
)
, and mixing few-shot with zero-shot outputs
(
Flemings et al., 2025
)
. Despite their differences, all these methods work only with text and are restricted to few-shot settings. This restriction arises because privacy cost accumulates with either the number of demonstrations or the tokens generated, and the noise required for strong privacy at scale destroys utility. For multimodal data, where a single image consumes hundreds of tokens
(
Bai et al., 2023
)
, even a handful of demonstrations exhaust both context capacity and privacy budget. To our knowledge, no prior work addresses differentially private in-context learning for multimodal data.
One way to scale beyond context limits is Multimodal Task
Vectors (MTV)
(
Huang et al., 2024
)
, which aggregates activation patterns from hundreds of examples into compact steering vectors applied at inference time. This bypasses context limits entirely, but MTV provides no privacy guarantees. The vectors directly encode patterns from demonstrations, exposing them to potential inference attacks. Practitioners must therefore choose between privacy risks with many-shot learning or few-shot protection that does not extend to images.
We introduce Differentially Private Multimodal Task Vectors (DP-MTV), the first framework enabling many-shot multimodal in-context learning with formal
(
ε
,
δ
)
(\varepsilon,\delta)
-differential privacy. Operating in activation space fundamentally changes the privacy problem. Instead of protecting each token or demonstration individually, we aggregate activation patterns first and privatize the aggregate. DP-MTV partitions private data into disjoint chunks where each individual’s data appears exactly once, clips each chunk’s contribution to bound sensitivity, and adds calibrated Gaussian noise to the mean. This requires only a single noise addition regardless of dataset size, enabling unlimited inference queries at zero additional privacy cost.
We evaluate DP-MTV on eight benchmarks spanning visual question answering and fine-grained classification using three VLM architectures. At
ε
=
1.0
\varepsilon=1.0
, DP-MTV achieves 49% accuracy on VizWiz compared to 55% for non-private MTV and 35% for zero-shot, preserving most of the gain from in-context learning under meaningful privacy constraints. We provide both a variant that uses public auxiliary data for efficiency and a fully-private variant requiring no auxiliary data.
Contributions.
•
We introduce DP-MTV, the first method for differentially
private many-shot multimodal in-context learning, enabling formal
(
ε
,
δ
)
(\varepsilon,\delta)
-DP guarantees for learning from hundreds of image-text demonstrations.
•
We show that operating in activation space with disjoint partitioning and per-layer clipping requires only a single noise addition, enabling unlimited inference queries at zero marginal
privacy cost.
•
We evaluate on eight benchmarks across three VLM architectures, demonstrating that formal privacy guarantees are achievable without sacrificing the core benefit of learning from many examples.

## Method

Figure 1
:
DP-MTV approach.
Construction (offline):
Partition data into disjoint chunks, extract and clip activations, compute the mean, add Gaussian noise (steps 1–2), then select heads via public data or a private mechanism (step 3).
Inference (online):
Replace activations at selected heads with private task vectors. Post-processing enables unlimited queries at no additional privacy cost.
3.1
Problem Setup
We consider a vision-language model with
L
L
transformer layers, each containing
H
H
attention heads of dimension
d
d
. Given a private dataset
𝒟
priv
\mathcal{D}_{\text{priv}}
of
N
N
image-question-answer triplets
(
x
,
q
,
a
)
(x,q,a)
, the goal is to enable many-shot in-context learning from
𝒟
priv
\mathcal{D}_{\text{priv}}
while satisfying
(
ε
,
δ
)
(\varepsilon,\delta)
-differential privacy. Standard DP composition pays privacy cost for each training example accessed and each inference query served. With hundreds of examples and unlimited queries, this accumulation exhausts any finite privacy budget.
Threat Model.
We protect each example in
𝒟
priv
\mathcal{D}_{\text{priv}}
against adversaries who observe model outputs and attempt to infer whether specific examples were used in training (membership inference) or extract sensitive attributes from them. The adversary can query the model arbitrarily but has no access to the training procedure or model internals.
3.2
Overview
Figure
1
illustrates our approach. MTV separates construction from inference, suggesting a natural privacy strategy: privatize the mean activations and head masks once during construction, then reuse them for unlimited queries without additional privacy cost. Two technical challenges emerge: computing private mean activations without paying cost for each training example, and selecting heads privately when no public data exists.
Standard approaches pay privacy cost for each example accessed, and with hundreds of training examples, even modest budgets like
ε
=
3.0
\varepsilon=3.0
would add so much noise that the model cannot learn from the data. Head selection poses a second challenge, since evaluating which heads are task-relevant requires labeled examples that also come from private data when no public alternative exists.
Our method addresses both challenges through a two-phase approach (Figure
1
). The
construction phase (offline)
partitions data into disjoint chunks so each example appears once, clips each chunk’s activations to bounded norm, computes the mean, and adds calibrated noise to protect privacy. Head selection either runs on public data at zero privacy cost or uses a private selection mechanism when no public data exists. The
inference phase (online)
processes queries by replacing activations at selected heads with the private mean, requiring no additional privacy cost.
3.3
Construction Phase
3.3.1
Private Mean Activations
Computing private mean activations requires balancing two competing goals: tight sensitivity bounds that minimize noise, and preserving enough signal for effective learning. We achieve this balance through disjoint partitioning combined with per-layer clipping.
We partition
𝒟
priv
\mathcal{D}_{\text{priv}}
into
m
m
disjoint chunks where each example appears exactly once. Each chunk contains one target example plus
K
K
demonstration examples. For VQA tasks, demonstrations are image-question-answer triplets that provide context. For classification tasks, demonstrations are image-label pairs showing examples of the relevant classes. Each chunk undergoes a forward pass through the VLM to extract activation patterns at selected layers
𝒮
⊆
[
L
]
\mathcal{S}\subseteq[L]
, producing activation tensor
a
i
∈
ℝ
|
𝒮
|
×
H
×
d
a_{i}\in\mathbb{R}^{|\mathcal{S}|\times H\times d}
.
Before aggregation, we clip activations independently for each layer. For layer
l
∈
𝒮
l\in\mathcal{S}
, the layer-level activation
a
i
(
l
)
∈
ℝ
H
×
d
a_{i}^{(l)}\in\mathbb{R}^{H\times d}
is clipped to norm at most
C
C
:
a
~
i
(
l
)
=
a
i
(
l
)
/
max
⁡
(
1
,
‖
a
i
(
l
)
‖
2
/
C
)
\tilde{a}_{i}^{(l)}=a_{i}^{(l)}/\max(1,\|a_{i}^{(l)}\|_{2}/C)
(2)
After clipping, we compute the mean
a
¯
=
1
m
​
∑
i
=
1
m
a
~
i
\bar{a}=\frac{1}{m}\sum_{i=1}^{m}\tilde{a}_{i}
.
Since each example appears in exactly one chunk and clipping bounds each chunk’s contribution, changing one example affects only one clipped tensor.
The
ℓ
2
\ell_{2}
-sensitivity is
Δ
2
=
|
𝒮
|
⋅
C
m
.
\Delta_{2}=\frac{\sqrt{|\mathcal{S}|}\cdot C}{m}.
(3)
The
|
𝒮
|
\sqrt{|\mathcal{S}|}
factor arises because clipping is applied independently per layer, and these contributions compose in
ℓ
2
\ell_{2}
norm.
With
|
𝒮
|
=
32
|\mathcal{S}|=32
, this yields
Δ
2
≈
5.66
​
C
m
\Delta_{2}\approx\frac{5.66C}{m}
.
We add Gaussian noise calibrated to this sensitivity using the analytic Gaussian mechanism
(
Balle and Wang, 2018
)
.
We release:
a
¯
priv
=
a
¯
+
𝒩
⁡
(
0
,
σ
2
​
I
)
.
\bar{a}^{\text{priv}}=\bar{a}+\mathcal{N}(0,\sigma^{2}I).
(4)
This satisfies
(
ε
tv
,
δ
)
(\varepsilon_{\text{tv}},\delta)
-differential privacy
(Theorem
3.1
).
Algorithm 1
Private Mean Activation Computation
Input:
𝒟
priv
\mathcal{D}_{\text{priv}}
(private dataset),
F
F
(VLM),
𝒮
\mathcal{S}
(selected layers),
K
K
(demonstrations per chunk),
C
C
(clipping threshold),
ε
tv
,
δ
\varepsilon_{\text{tv}},\delta
(privacy parameters)
Output:
a
¯
priv
∈
ℝ
|
𝒮
|
×
H
×
d
\bar{a}^{\text{priv}}\in\mathbb{R}^{|\mathcal{S}|\times H\times d}
(private mean activations)
1
Partition
𝒟
priv
\mathcal{D}_{\text{priv}}
into
m
m
disjoint chunks
𝒞
i
=
{
target
i
,
demo
i
,
1
,
…
,
demo
i
,
K
}
\mathcal{C}_{i}=\{\text{target}_{i},\text{demo}_{i,1},\ldots,\text{demo}_{i,K}\}
;
⊳
\rhd
Each example in exactly one chunk
2
for
i
←
1
i\leftarrow 1
to
m
m
do
3
a
i
←
Extract
​
(
F
,
𝒞
i
,
𝒮
)
a_{i}\leftarrow\text{Extract}(F,\mathcal{C}_{i},\mathcal{S})
;
⊳
\rhd
Forward pass chunk
𝒞
i
\mathcal{C}_{i}
4
for
l
∈
𝒮
l\in\mathcal{S}
do
5
a
~
i
(
l
)
←
a
i
(
l
)
⋅
min
⁡
(
1
,
C
‖
a
i
(
l
)
‖
2
)
\tilde{a}_{i}^{(l)}\leftarrow a_{i}^{(l)}\cdot\min\left(1,\frac{C}{\|a_{i}^{(l)}\|_{2}}\right)
;
⊳
\rhd
Per-layer clipping
6
a
¯
←
1
m
​
∑
i
=
1
m
a
~
i
\bar{a}\leftarrow\frac{1}{m}\sum_{i=1}^{m}\tilde{a}_{i}
;
⊳
\rhd
Aggregate clipped activations
7
Δ
2
←
|
𝒮
|
⋅
C
m
\Delta_{2}\leftarrow\frac{\sqrt{|\mathcal{S}|}\cdot C}{m}
,
σ
2
←
AnalyticGaussian
​
(
Δ
2
,
ε
tv
,
δ
)
\sigma^{2}\leftarrow\text{AnalyticGaussian}(\Delta_{2},\varepsilon_{\text{tv}},\delta)
;
⊳
\rhd
Sensitivity and noise scale
8
a
¯
priv
←
a
¯
+
𝒩
⁡
(
0
,
σ
2
​
I
)
\bar{a}^{\text{priv}}\leftarrow\bar{a}+\mathcal{N}(0,\sigma^{2}I)
;
⊳
\rhd
Add Gaussian noise
9
return
a
¯
priv
\bar{a}^{\text{priv}}
3.3.2
Attention Head Selection
Mean activations must be injected into task-relevant attention heads. We use REINFORCE
(
Williams, 1992
)
to learn which heads to modify by training Bernoulli distributions over attention heads and sampling binary masks that maximize task performance via policy gradients. We consider two scenarios based on data availability.
Public-Data Variant.
When public examples from a related distribution exist, we run REINFORCE entirely on this public data at zero privacy cost. The public data need not match
𝒟
priv
\mathcal{D}_{\text{priv}}
exactly—similar task structure suffices. For medical VQA, public examples might come from different hospitals or imaging modalities. For document understanding, public forms from different domains provide adequate signal. This variant concentrates the full privacy budget
(
ε
tv
,
δ
)
(\varepsilon_{\text{tv}},\delta)
on privatizing mean activations. The final system satisfies
(
ε
tv
,
δ
)
(\varepsilon_{\text{tv}},\delta)
-DP since head selection with post-processing preserves privacy (Theorem
3.2
).
Private-Only Variant.
When no public data exists, we privatize the selection of the final mask via noisy top-
k
k
selection with limited domain
(
Durfee and Rogers, 2019
)
. We sample candidate masks from the learned Bernoulli distribution and retain the most frequently occurring ones. For each candidate, we compute an aggregate score by evaluating it on private validation examples, clipping per-example cross-entropy losses to a bounded range and summing them. We then apply the Gumbel mechanism
(
Durfee and Rogers, 2019
)
, adding Gumbel noise with scale
C
sel
/
ε
sel
C_{\text{sel}}/\varepsilon_{\text{sel}}
to each score and selecting the mask with the highest noisy score. Since we select from a limited domain of candidate masks rather than all
2
|
𝒮
|
×
H
2^{|\mathcal{S}|\times H}
possible masks, tight privacy bounds are achievable even with small
ε
sel
\varepsilon_{\text{sel}}
values. The total privacy cost is
(
ε
tv
+
ε
sel
,
δ
)
(\varepsilon_{\text{tv}}+\varepsilon_{\text{sel}},\delta)
by composition (Theorem
3.3
). Slightly tighter bounds could be obtained using a numerical approach
(
Gopi et al., 2021
)
, but the practical benefit would be small since we compose only two mechanisms.
3.4
Inference Phase
During inference, the model processes queries using only the private mean activations
a
¯
priv
\bar{a}^{\text{priv}}
and head mask
𝐦
\mathbf{m}
computed during construction. For each query, the model performs a standard forward pass. At each selected attention head where
𝐦
l
,
h
=
1
\mathbf{m}_{l,h}=1
, we intercept the computed activation and replace it with the corresponding component of
a
¯
priv
\bar{a}^{\text{priv}}
before continuing the forward pass. The model then generates an answer using these modified activations.
This inference procedure satisfies the post-processing property of differential privacy. Since the private artifacts
(
a
¯
priv
,
𝐦
)
(\bar{a}^{\text{priv}},\mathbf{m})
were released with privacy guarantees during construction, any deterministic computation on these artifacts preserves those guarantees. The model can serve unlimited queries without accumulating additional privacy cost, making deployment practical for real-world applications where query volume is unpredictable.
3.5
Privacy Analysis
We establish privacy guarantees for both deployment variants. Full proofs appear in Appendix
D
.
Theorem 3.1
(Private Mean Activations)
.
Disjoint partitioning ensures each record affects exactly one chunk, and per-layer clipping bounds each chunk’s contribution. The
ℓ
2
\ell_{2}
-sensitivity is
Δ
2
=
|
𝒮
|
⋅
C
/
m
\Delta_{2}=\sqrt{|\mathcal{S}|}\cdot C/m
, which is
H
\sqrt{H}
times smaller than per-head clipping, reducing noise by a factor of
H
≈
5.66
×
\sqrt{H}\approx 5.66\times
for models with
H
=
32
H=32
heads.
Theorem 3.2
(Public-Data Variant)
.
When head selection runs entirely on public data
𝒟
pub
\mathcal{D}_{\text{pub}}
, the complete system releasing
(
a
¯
priv
,
𝐦
)
(\bar{a}^{\text{priv}},\mathbf{m})
satisfies
(
ε
tv
,
δ
)
(\varepsilon_{\text{tv}},\delta)
-differential privacy with respect to
𝒟
priv
\mathcal{D}_{\text{priv}}
.
Head selection on public data incurs zero privacy cost. Inference applies a deterministic function to the released artifacts; by the post-processing property, this preserves the
(
ε
tv
,
δ
)
(\varepsilon_{\text{tv}},\delta)
guarantee for unlimited queries.
Theorem 3.3
(Private-Only Variant)
.
When head selection uses the Gumbel mechanism over
k
¯
\bar{k}
candidates with loss clipping threshold
C
sel
C_{\text{sel}}
, the complete system satisfies
(
ε
tv
+
ε
sel
,
δ
)
(\varepsilon_{\text{tv}}+\varepsilon_{\text{sel}},\delta)
-differential privacy.
Mean activations satisfy
(
ε
tv
,
δ
)
(\varepsilon_{\text{tv}},\delta)
-DP by Theorem
3.1
. The Gumbel mechanism provides
(
ε
sel
,
0
)
(\varepsilon_{\text{sel}},0)
-DP for selecting from the limited domain
(
Durfee and Rogers, 2019
)
. Basic composition yields the total guarantee. Inference remains post-processing.
