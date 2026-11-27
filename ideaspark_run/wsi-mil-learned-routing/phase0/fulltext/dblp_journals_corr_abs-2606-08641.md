# Learnable Token Sparsification for Efficient Gigapixel Whole Slide Image Reasoning

paper_id: dblp:journals/corr/abs-2606-08641
tier: H
source_used: html_arxiv
warning: none

## Intro

Vision-language models (VLMs)
[
1
,
2
,
3
,
4
]
have catalyzed a paradigm shift in computational pathology, enabling interactive diagnostic reasoning and slide-level question answering. However, scaling these models to gigapixel Whole-Slide Images (WSIs) presents a fundamental computational bottleneck. A single WSI typically generates over
10
5
10^{5}
patches
[
5
,
6
]
, whose end-to-end processing amplifies the quadratic self-attention complexity and memory overhead during the large language model (LLM) prefill stage, rendering dense visual ingestion intractable
[
7
,
8
,
9
]
.
To mitigate this sequence explosion, prevailing paradigms resort to training-free visual token reduction. Spatial sampling strategies restrict the input to a fixed context window by uniformly or randomly discarding most patches
[
10
]
. Training-free pruning methods rely on proxy metrics such as attention magnitude or visual similarity
[
11
,
12
,
13
,
14
]
to filter tokens before generative reasoning. While computationally efficient, these filters treat compression merely as identifying background noise, overlooking the extreme sparsity of pathology data where decisive diagnostic evidence, such as micro-metastases, often occupies less than 1% of the slide.
To prevent information loss, recent efforts have shifted toward learnable token selection, exploring semantic slot aggregation for compact visual representations. Yet, routing only the most informative tokens to the LLM inherently requires discrete, hard-gating decisions such as Hard Top-
K
K
[
15
]
, which are fundamentally non-differentiable
[
16
]
. Existing frameworks circumvent this by relying on surrogate objectives, external bounding-box annotations, or intrusive routing layers deep within transformer blocks
[
17
]
, disrupting pre-trained language priors and hindering end-to-end multimodal alignment (see
Figure
1
).
We address this bottleneck by reconceptualizing WSI token pruning as
learnable sparsity
. Instead of static, training-free spatial discard, we enable the model to autonomously learn an optimal token pruning strategy via continuous optimization. We propose a decoupled routing framework. To establish continuous gradients for the non-differentiable pruning operation during training, we introduce SparseLearn. Guided by a Soft Top-
K
K
operator, SparseLearn employs a continuous variance-preserving (VP) noise gate to modulate each patch’s information flow, creating continuous gradients without removing tokens. A diagonal-attention Denoiser subsequently repairs latent distribution shifts while strictly preventing spatial information leakage. At inference, the SparseLearn module is entirely detached; a deterministic Hard Top-
K
K
operator executes token pruning based on the trained Scorer, adding zero computational latency.
Our contributions are summarized as follows:
(1) We reformulate WSI token pruning from training-free pruning into a learnable sparsity paradigm, optimized end-to-end through continuous gradients without auxiliary losses or architectural intrusions into the frozen LLM.
(2) We introduce a decoupled routing mechanism. To bridge the optimization gap of discrete Top-
K
K
token selection, we design SparseLearn, a training module pairing a VP noise gate with diagonal-attention denoising to establish continuous gradients.
(3) Empirical evaluations validate our framework under a strict sparsity budget. Enforcing a fixed 32-token budget, our approach achieves an average 58-fold reduction in visual sequence length and a maximum 128-fold dynamic compression limit. Under this compact regime, our framework yields 73.32% overall accuracy on SlideBench (TCGA), with competitive zero-shot generalization on SlideBench (BCNB) and WSI-VQA*.
Figure 1:
Illustration of WSI sparsity and pruning methods.
The left panel highlights the inherent sparsity of WSIs, where critical tumor regions are submerged in redundant normal tissue. The right panel contrasts training-free sampling with learning-based pruning, noting that the latter leverages loss feedback for better generalization in LLMs.

## Method

Figure 2:
Overview of our framework.
Frozen encoders extract visual and textual features. To mitigate LLM context bottlenecks, a learnable sparsity mechanism dynamically reduces visual tokens via decoupled routing.
Training path
: To enable continuous gradients for discrete pruning, the SparseLearn module computes token importance (
s
i
s_{i}
) via a Scorer, mapped to continuous weights (
α
\alpha
) using Soft Top-
K
K
. A VP Noise Gate injects
α
\alpha
-scaled VP noise for continuous optimization without token removal, while a Denoiser recovers perturbed representations.
Inference path
: SparseLearn is detached. Guided solely by the trained Scorer, a Hard Top-
K
K
operator executes deterministic token pruning, retaining critical pathology features with zero computational overhead. Fire and snowflake icons denote trainable and frozen modules.
3.1
System Formalization
Given a WSI
ℐ
\mathcal{I}
, we first discretize it into a sequence of
N
N
non-overlapping patches
{
p
n
}
n
=
1
N
\{p_{n}\}_{n=1}^{N}
, and extract the corresponding visual feature sequence:
𝐗
v
=
{
x
1
,
x
2
,
…
,
x
N
}
∈
ℝ
N
×
d
v
\mathbf{X}^{v}=\{x_{1},x_{2},\dots,x_{N}\}\in\mathbb{R}^{N\times d_{v}}
where
d
v
d_{v}
denotes the feature dimension of the visual encoder. This step establishes the initial comprehensive representation of the visual information.
However, the extensive visual sequence of length
N
N
generated by WSI imposes a quadratic computational and memory burden on the self-attention mechanism. Given that the forward pass of the visual encoder accounts for less than 5% of the total overhead, whereas the LLM’s prefill stage for processing long visual prefixes constitutes the primary computational bottleneck, we introduce a learnable token pruning framework between the visual encoder
ℰ
v
\mathcal{E}_{v}
and the projection layer
𝐏
v
→
ℓ
\mathbf{P}_{v\to\ell}
.
Figure
2
illustrates the complete pipeline, wherein WSI patches and text prompts are processed in parallel before fusion (a), and the token routing process is decoupled into two equivalent paths for training and inference (b). To drive the training phase without losing differentiability, we introduce
SparseLearn
, a specialized training module comprising a learnable scorer
𝒮
θ
\mathcal{S}_{\theta}
(parameterized by
θ
\theta
) and a lightweight denoiser
𝒟
ω
\mathcal{D}_{\omega}
(parameterized by
ω
\omega
). These components aim to learn an optimal pruning strategy under a strict sparsity budget
K
K
(
K
≪
N
K\ll N
).
Training path.
During training, the scorer
𝒮
θ
\mathcal{S}_{\theta}
computes per-token importance scores, which are subsequently polarized by a differentiable Soft Top-
K
K
operator under the fixed sparsity budget
K
K
. Instead of directly discarding tokens—which would sever gradients—we maintain the full sequence length
N
N
by applying a VP noise gating mechanism within the SparseLearn module. Noise is injected with a magnitude inversely proportional to each token’s polarized score, generating a continuous noise-injected sequence
𝐗
~
v
\tilde{\mathbf{X}}^{v}
. The lightweight denoiser
𝒟
ω
\mathcal{D}_{\omega}
then processes this perturbed sequence to restore the perturbed representations before forwarding the representations through the projection layer
𝐏
v
→
ℓ
\mathbf{P}_{v\to\ell}
to the LLM. We jointly optimize the scorer parameters
θ
\theta
, the denoiser parameters
ω
\omega
, and the low-rank adaptation (LoRA) parameters
ϕ
\phi
of the LLM via the negative log-likelihood (NLL) loss for next-token prediction:
min
θ
,
ω
,
ϕ
⁡
𝒥
NLL
​
(
f
LLM
​
(
[
𝒟
ω
​
(
𝐗
~
v
)
​
𝐏
v
→
ℓ
;
ℰ
t
​
(
T
)
]
,
Θ
,
ϕ
)
,
{
y
t
∗
}
)
\min_{\theta,\omega,\phi}\mathcal{J}_{\text{NLL}}\left(f_{\text{LLM}}\left([\mathcal{D}_{\omega}(\tilde{\mathbf{X}}^{v})\mathbf{P}_{v\to\ell};\mathcal{E}_{t}(T)];\Theta,\phi\right),\{y_{t}^{*}\}\right)
(1)
where
Θ
\Theta
denotes the frozen original parameters of the LLM,
ℰ
t
​
(
T
)
\mathcal{E}_{t}(T)
is the text prompt embedding, and
{
y
t
∗
}
\{y_{t}^{*}\}
represents the ground-truth targets.
Inference path.
To execute the learned token pruning, the denoiser and noise injection mechanisms of SparseLearn are completely detached. The system relies entirely on the trained scorer
𝒮
θ
\mathcal{S}_{\theta}
to evaluate token importance and executes a deterministic hard pruning strategy. It directly retains the top
K
K
most representative feature vectors via a standard hard Top-
K
K
operator:
𝐗
^
v
=
Top-
​
K
​
(
𝐗
v
,
𝒮
θ
​
(
𝐗
v
)
,
K
)
∈
ℝ
K
×
d
v
\hat{\mathbf{X}}^{v}=\text{Top-}K(\mathbf{X}^{v},\mathcal{S}_{\theta}(\mathbf{X}^{v}),K)\in\mathbb{R}^{K\times d_{v}}
(2)
In this process, the retained tokens
𝐗
^
v
\hat{\mathbf{X}}^{v}
must preserve their spatial position indices from the original sequence. This design ensures that the rotary position embedding (RoPE) within the LLM can accurately capture the geometric topological correlations among tokens, a property crucial for understanding the spatial morphology of pathological tissues.
Through this two-stage formalization, we reformulate WSI token pruning as a learnable sparsity problem. Under this framework, the scorer
𝒮
θ
\mathcal{S}_{\theta}
is optimized under a strict sparsity budget, where it must learn to prioritize the most informative tokens. It must learn to identify and prioritize the transmission of critical pathological semantics for downstream diagnostic reasoning under a strict sparsity budget, thereby achieving efficient end-to-end analysis of high-resolution WSI.
3.2
Learnable Token Scorer with Soft Top-
K
Selection
The scorer
𝒮
θ
\mathcal{S}_{\theta}
comprises
L
L
lightweight Transformer encoder blocks followed by a linear projection, mapping each of the
N
N
tokens to a scalar importance score:
𝐬
=
𝒮
θ
​
(
𝐗
v
)
∈
ℝ
N
.
\mathbf{s}=\mathcal{S}_{\theta}(\mathbf{X}^{v})\in\mathbb{R}^{N}.
(3)
To transform these raw scores into continuous weights under a strict sparsity budget, we employ the Soft Top-
K
K
operator
Φ
K
\Phi_{K}
. Raw scores are first z-score normalized for numerical stability, then mapped through
Φ
K
\Phi_{K}
:
𝜶
=
Φ
K
​
(
𝐬
^
/
τ
)
∈
[
0
,
1
]
N
,
with
∑
i
=
1
N
α
i
≈
K
,
\boldsymbol{\alpha}=\Phi_{K}\!\left(\hat{\mathbf{s}}\,/\,\tau\right)\in[0,1]^{N},\quad\text{with}\quad\sum_{i=1}^{N}\alpha_{i}\approx K,
(4)
where
𝐬
^
\hat{\mathbf{s}}
denotes the normalized scores and
τ
>
0
\tau>0
is the temperature parameter. Conceptually,
Φ
K
\Phi_{K}
functions as a smooth, temperature-scaled mapping similar to softmax. The primary difference lies in the normalization constraint: unlike softmax, which requires
∑
i
α
i
=
1
\sum_{i}\alpha_{i}=1
,
Φ
K
\Phi_{K}
enforces
∑
i
α
i
=
K
\sum_{i}\alpha_{i}=K
, modifying the operation into a sparsity-constrained soft assignment.
Furthermore, an implicit data-dependent threshold distinguishes
Φ
K
\Phi_{K}
from softmax by pushing the output scores toward
0
0
or
1
1
, resulting in a bimodal distribution instead of being spread across all tokens. Given the fixed sparsity budget
K
K
, the scorer naturally learns to identify
which
tokens to retain, rather than determining
how many
. During training,
τ
\tau
is annealed from
τ
start
\tau_{\mathrm{start}}
to
τ
end
\tau_{\mathrm{end}}
using a cosine schedule. At larger values of
τ
\tau
, the assigned weights remain diffuse, and as
τ
→
0
\tau\to 0
, they asymptotically approximate the deterministic binary mask used for token pruning at inference.
3.3
Continuous Gradients via Noise Injection
Having obtained the polarized importance scores
𝜶
\boldsymbol{\alpha}
from the Soft Top-
K
K
operator, we must restrict the information transmission to the downstream LLM. Implementing a standard hard Top-
K
K
pruning directly discards low-scoring tokens, introducing a discrete discontinuity that produces zero gradients almost everywhere and fundamentally prevents end-to-end optimization. To circumvent this non-differentiability and establish continuous gradients while strictly enforcing the sparsity budget, we maintain the constant sequence length
N
N
and modulate the token-wise information through continuous noise injection.
Specifically, we implement a VP noise gating mechanism. For the
i
i
-th visual token
x
i
∈
ℝ
d
v
x_{i}\in\mathbb{R}^{d_{v}}
, the noise-injected representation
x
~
i
\tilde{x}_{i}
is formulated as:
x
~
i
=
α
i
​
x
i
+
1
−
α
i
​
ϵ
i
,
ϵ
i
∼
𝒩
⁡
(
𝟎
,
𝐈
d
v
)
\tilde{x}_{i}=\sqrt{\alpha_{i}}\,x_{i}+\sqrt{1-\alpha_{i}}\,\boldsymbol{\epsilon}_{i},\quad\boldsymbol{\epsilon}_{i}\sim\mathcal{N}(\mathbf{0},\mathbf{I}_{d_{v}})
(5)
where
𝐈
d
v
∈
ℝ
d
v
×
d
v
\mathbf{I}_{d_{v}}\in\mathbb{R}^{d_{v}\times d_{v}}
is the identity matrix. From an information-theoretic perspective, this operation establishes a differentiable proxy for discrete token removal. When
α
i
→
1
\alpha_{i}\to 1
for diagnostically critical tokens, the noise component diminishes, preserving the original feature; when
α
i
→
0
\alpha_{i}\to 0
, the visual signal is subsumed by isotropic Gaussian noise. Intermediate values yield a smooth interpolation between these two states.
To ensure
Var
​
(
x
~
i
)
≈
Var
​
(
x
i
)
\text{Var}(\tilde{x}_{i})\approx\text{Var}(x_{i})
, we design the noise injection using coefficients
α
i
\sqrt{\alpha_{i}}
and
1
−
α
i
\sqrt{1-\alpha_{i}}
. This VP formulation is mathematically grounded by the fact that standard visual encoders typically output layer-normalized features. Preserving this latent feature scale is critical to preventing distribution shifts that would otherwise destabilize the LLM. Through this explicit design, the scorer dictates the noise magnitude—and consequently the effective information flow—of each token during optimization. As empirically verified in Section 4, this continuous VP gating successfully simulates the information restriction behavior of deterministic hard Top-
K
K
token pruning.
3.4
Lightweight Denoiser with Diagonal Attention
While the VP gating ensures macroscopic variance stability across the feature sequence, the localized addition of Gaussian noise inherently perturbs the latent distribution of individual tokens. This deviation is most severe for tokens assigned low importance scores, where the visual signal is largely overshadowed by noise. To realign these perturbed representations with the manifold expected by the frozen LLM, we append a lightweight denoiser
𝒟
ω
\mathcal{D}_{\omega}
instantiated as a single Transformer encoder block.
Applying standard global self-attention over the noise-injected sequence would allow semantic details to propagate from high-fidelity tokens to heavily noised ones via the attention matrix. Such cross-token communication would inadvertently circumvent the precise sparsity bottlenecks established by the preceding VP gate. To eliminate this risk, we implement a
diagonal attention
strategy: an identity mask isolates each token, restricting it to self-reference only. Consequently, the self-attention module reduces to a point-wise nonlinear mapping, operating strictly through the value projection and feed-forward networks. This structural constraint guarantees zero spatial leakage while providing the necessary representational capacity to bridge the distribution gap. The denoiser is not utilized during inference, incurring zero computational latency.
