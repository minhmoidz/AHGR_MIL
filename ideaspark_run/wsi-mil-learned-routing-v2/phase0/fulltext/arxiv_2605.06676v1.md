# LKV: End-to-End Learning of Head-wise Budgets and Token Selection for LLM KV Cache Eviction

paper_id: arxiv:2605.06676v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Processing long contexts is essential for Large Language Models (LLMs) applications
like repository-level code analysis
(
Zhang et al., 2023a
)
and multi-document question answering
(
Liu et al., 2024a
)
.
However, processing these extensive inputs imposes a prohibitive
memory wall
(
Gholami et al., 2024
;
Dao et al., 2022
)
.
As the model encodes a long sequence, the accumulation of Key-Value (KV) states triggers an immediate bottleneck
(
Pope et al., 2023
;
Kwon et al., 2023
)
, which severely limits the maximum handleable context length and drastically reduces inference throughput on memory-constrained hardware
(
Sheng et al., 2023
)
.
To overcome this barrier, KV Cache Eviction has emerged as a vital technique
(
Liu et al., 2023
;
Zhang et al., 2023b
)
.
The core principle involves dynamically identifying and discarding non-essential tokens while retaining critical information, thereby mitigating memory growth as sequence length increases.
By aggressively compressing the KV cache, eviction significantly reduces memory footprints for applications such as high-throughput serving and on-device deployment, enabling models to sustain high-performance generation over extended contexts within finite memory budgets
(
Ge et al., 2023
;
Li et al., 2024a
)
.
Current approaches, however, remain constrained by interconnected limitations across budget allocation and token selection.
First, early methods like H2O
(
Zhang et al., 2023b
)
and SnapKV
(
Li et al., 2024a
)
largely adopt uniform budgets, ignoring the significant heterogeneity of attention heads where critical information is sparse and non-uniformly distributed.
Second, while advanced strategies attempt to address this, they are trapped by rigid priors or costly proxies.
PyramidKV
(
Cai et al., 2025
)
enforces a static layer-wise decay that fails to accommodate intermediate retrieval heads.
Meanwhile, adaptive methods like Ada-KV
(
Feng et al., 2025b
)
and D2O
(
Wan et al., 2025
)
rely on calculating attention scores to allocate budgets or select tokens.
This creates an inference-time circular dependency: identifying important components requires performing the heavy query-key interactions (
O
⁡
(
t
2
)
O(t^{2})
complexity) that we aim to avoid, preventing true query-agnostic acceleration
(
Adnan et al., 2024
)
.
Third, and most critically, optimizing these
proxy metrics
(attention weights) rather than the task objective often necessitates manual safeguards to ensure stability.
For budget allocation, methods frequently enforce generic constraints (e.g., minimum budget thresholds)
(
Feng et al., 2025b
;
Fu et al., 2025
)
to prevent over-pruning specific heads.
For token selection, they rely on fixed
“recent windows”
or
“attention sinks”
(
Xiao et al., 2023
;
Feng et al., 2025a
)
to maintain fluency.
While these generic priors act as effective stabilizers, they impose a prescriptive structure that constrains the model from autonomously discovering complex sparsity patterns that deviate from hand-crafted rules.
We posit that optimal KV compression should be an end-to-end learned capability rather than a collection of heuristic rules.
Instead of relying on manual rules, the task objective itself should directly guide the optimization of both macro-level budget allocation (e.g., distinguishing critical retrieval heads from streaming heads) and micro-level token utility (e.g., balancing distant anchors against recent local context).
We introduce
LKV
(
L
earned
KV
E
viction),
which, to the best of our knowledge, is the first framework that reformulates KV cache compression as a unified, end-to-end differentiable optimization problem.
Figure 1
:
KV budget allocation policies (15% retention).
(a)
SnapKV: Uniform.
(b)
PyramidKV: Layer-wise decay.
(c)
DuoAttention: Rigid binary classification (Retrieval vs. Streaming).
(d)
Ada-SnapKV: Adaptive within layers but with uniform layer priors.
(e)
LKV
(Ours): Learned global, fine-grained policy optimizing task objectives without rigid priors.
As visualized in Figure
1
,
LKV
reshapes resource allocation for all KV heads.
Unlike uniform (Figure
1
a), rigid structural priors (Figure
1
b-c) enforcing layer-wise decay or strict binary dichotomies, or heuristic adaptation (Figure
1
d) relying on noisy proxies,
LKV
learns a globally optimized, constraint-free policy that directs budgets to the most critical heads purely on demand.
LKV-H
(Global Learned Budgeting) enables global competition by flattening the head structure, allowing every head to compete for the total budget via learnable embeddings.
This breaks the
“pyramidal”
trap: as shown in Figure
1
d,
LKV
freely assigns high budgets to deeper layers if the task demands, whereas Ada-KV remains confined by static decay.
The allocation is learned entirely from data, without relying on heuristics or safeguard hyperparameters.
Simultaneously,
LKV-T
(Matrix-Free Selection) predicts token utility directly from KV states via a lightweight network.
This design enables matrix-free selection with negligible linear
O
⁡
(
t
)
O(t)
overhead, avoiding costly
O
⁡
(
t
2
)
O(t^{2})
attention computation.
Notably,
LKV
operates layer-by-layer during the prefill phase, effectively evicting tokens to lower peak memory consumption.
We train
LKV
end-to-end via self-distillation
(
Zhang et al., 2019
)
.
Extensive experiments on LongBench
(
Bai et al., 2024
)
and RULER
(
Hsieh et al., 2024
)
demonstrate that
LKV
significantly outperforms state-of-the-art baselines.
Our analysis further reveals that the
learned global budget
contributes more to performance gains than the selection policy itself, demonstrating the importance of precise, head-level resource allocation. Our contributions are summarized as follows:
•
We propose
LKV
, the first framework to transform KV eviction into an end-to-end differentiable learning problem, eliminating the need for hand-crafted heuristics, minimum budgets, or forced recent windows.
•
We introduce
LKV-H
, a global budgeting mechanism that uncovers intrinsic head importance, and
LKV-T
, a matrix-free selector for efficient inference.
•
We achieve SOTA performance on long-context benchmarks and provide new insights: learned budgeting is the dominant factor in compression quality.

## Method

Figure 2
:
Overview of
LKV
.
Left (LKV-H):
Learns global budget ratios
𝐫
\mathbf{r}
from head embeddings.
Middle (LKV-T):
Performs differentiable, query-agnostic token selection via Soft-TopK.
Right:
End-to-end optimization via self-distillation against a frozen teacher.
3.1
Preliminaries and Problem Formulation
Consider a Decoder-only Large Language Model (LLM) with
L
L
layers. We focus our formulation on the
Key-Value (KV) heads
, as they constitute the memory bottleneck. Let
H
H
denote the number of KV heads per layer. This generalized setting naturally accommodates both multi-head attention (MHA) and grouped-query attention (GQA), where multiple query heads may share a single KV head
(
Vaswani et al., 2017
;
Ainslie et al., 2023
)
. Given an input sequence of tokens
x
1
,
…
,
x
t
x_{1},\dots,x_{t}
, the model generates the next token
x
t
+
1
x_{t+1}
in an autoregressive manner.
The KV Cache Bottleneck.
During autoregressive generation at step
t
t
, the model maintains a KV cache
𝒞
t
=
{
(
𝐊
≤
t
(
l
,
h
)
,
𝐕
≤
t
(
l
,
h
)
)
}
l
=
1
,
h
=
1
L
,
H
\mathcal{C}_{t}=\{(\mathbf{K}^{(l,h)}_{\leq t},\mathbf{V}^{(l,h)}_{\leq t})\}_{l=1,h=1}^{L,H}
to avoid redundant computations. Here,
𝐊
,
𝐕
∈
ℝ
t
×
d
\mathbf{K},\mathbf{V}\in\mathbb{R}^{t\times d}
represent the stacked key and value states for the
h
h
-th KV head in layer
l
l
. As the sequence length
t
t
increases, the memory footprint of
𝒞
t
\mathcal{C}_{t}
grows linearly, imposing a significant
memory wall
on system throughput. The standard attention output for a query
𝐪
t
\mathbf{q}_{t}
attending to this cache is computed as:
𝐨
t
=
Softmax
​
(
𝐪
t
​
(
𝐊
≤
t
)
⊤
d
)
​
𝐕
≤
t
.
\mathbf{o}_{t}=\text{Softmax}\left(\frac{\mathbf{q}_{t}(\mathbf{K}_{\leq t})^{\top}}{\sqrt{d}}\right)\mathbf{V}_{\leq t}.
(1)
Problem Formulation.
Our objective is to compress
𝒞
t
\mathcal{C}_{t}
by learning a binary retention mask
𝐌
∈
{
0
,
1
}
L
×
H
×
t
\mathbf{M}\in\{0,1\}^{L\times H\times t}
for all KV cache items. Crucially, this mask operates at the KV-head level, ensuring that any eviction decision is consistently applied across all query heads sharing that KV cache. We define a target global retention ratio
R
∈
(
0
,
1
)
R\in(0,1)
, which determines the total KV budget at step
t
t
as
B
total
=
⌊
R
⋅
L
⋅
H
⋅
t
⌋
B_{\text{total}}=\lfloor R\cdot L\cdot H\cdot t\rfloor
. We formulate
LKV
as an end-to-end optimization problem to minimize the discrepancy between the full-cache and compressed models:
min
ϕ
𝔼
x
∼
𝒟
​
[
ℒ
⁡
(
LLM
​
(
𝒞
full
)
,
LLM
​
(
𝐌
⊙
𝒞
full
,
ϕ
)
)
]
\displaystyle\min_{\phi}\quad\mathbb{E}_{x\sim\mathcal{D}}\left[\mathcal{L}\left(\text{LLM}(\mathcal{C}_{\text{full}}),\text{LLM}(\mathbf{M}\odot\mathcal{C}_{\text{full}};\phi)\right)\right]
(2)
s.t.
‖
𝐌
‖
0
=
∑
l
=
1
L
∑
h
=
1
H
‖
𝐦
(
l
,
h
)
‖
0
≤
B
total
.
\displaystyle\text{s.t.}\quad\|\mathbf{M}\|_{0}=\sum_{l=1}^{L}\sum_{h=1}^{H}\|\mathbf{m}^{(l,h)}\|_{0}\leq B_{\text{total}}.
where
ϕ
\phi
represents the learnable parameters of
LKV
, and
ℒ
\mathcal{L}
denotes the distillation loss function, which will be detailed in Section
3.5
.
The overall framework of
LKV
is illustrated in Figure
2
.
We now describe the core components of our method in detail.
3.2
The Differentiable Soft-TopK Operator
End-to-end learning requires a differentiable approximation of the discrete Top-
k
k
selection. Standard heuristic methods often rely on non-differentiable sorting or local statistics, which block the gradient flow required for optimizing the budget allocation and selection policy. To bridge this gap, we adopt the
Soft-TopK Operator
, denoted as
𝒮
​
𝒯
k
​
(
⋅
)
\mathcal{ST}_{k}(\cdot)
, which is based on the smooth approximation framework explored by
Su (2024)
. Unlike simple temperature-scaled approximations, this formulation guarantees rigorous constraint satisfaction and numerical stability.
Mathematical Definition.
Let
𝐱
∈
ℝ
n
\mathbf{x}\in\mathbb{R}^{n}
be the input score vector and
k
∈
(
0
,
n
)
k\in(0,n)
be the target parameter. We define the element-wise Soft-TopK operator with an input-dependent threshold
λ
⁡
(
𝐱
)
\lambda(\mathbf{x})
as:
𝒮
​
𝒯
k
​
(
𝐱
)
i
≜
f
⁡
(
x
i
−
λ
⁡
(
𝐱
)
)
s.t.
∑
i
=
1
n
f
⁡
(
x
i
−
λ
⁡
(
𝐱
)
)
=
k
.
\mathcal{ST}_{k}(\mathbf{x})_{i}\triangleq f(x_{i}-\lambda(\mathbf{x}))\quad\text{s.t.}\quad\sum_{i=1}^{n}f(x_{i}-\lambda(\mathbf{x}))=k.
We employ the CDF of the Laplace distribution as
f
f
for its symmetric gradients and analytical tractability:
f
⁡
(
z
)
=
1
2
​
(
1
+
sgn
​
(
z
)
​
(
1
−
e
−
|
z
|
)
)
f(z)=\frac{1}{2}(1+\text{sgn}(z)(1-e^{-|z|}))
. Consequently, the core challenge lies in analytically determining
λ
⁡
(
𝐱
)
\lambda(\mathbf{x})
such that the summation constraint is strictly satisfied.
Closed-Form Solution for
λ
\lambda
.
To strictly enforce the budget constraint, we derive an analytical solution for the threshold
λ
⁡
(
𝐱
)
\lambda(\mathbf{x})
.
Assuming sorted inputs, the constraint
∑
f
⁡
(
x
i
−
λ
)
=
k
\sum f(x_{i}-\lambda)=k
yields a quadratic equation in terms of
e
λ
e^{\lambda}
. The valid root provides the explicit closed-form:
λ
⁡
(
𝐱
)
=
log
⁡
(
(
k
−
m
)
2
+
S
1
​
S
2
−
(
k
−
m
)
S
1
)
,
\lambda(\mathbf{x})=\log\left(\frac{\sqrt{(k-m)^{2}+S_{1}S_{2}}-(k-m)}{S_{1}}\right),
(3)
where the partial sums are defined as
S
1
=
∑
i
=
1
m
e
−
x
i
S_{1}=\sum_{i=1}^{m}e^{-x_{i}}
and
S
2
=
∑
i
=
m
+
1
n
e
x
i
S_{2}=\sum_{i=m+1}^{n}e^{x_{i}}
.
This analytical formulation guarantees exact budget satisfaction and maintains end-to-end differentiability with respect to both input scores
𝐱
\mathbf{x}
and the budget parameter
k
k
.
Detailed derivation, numerical stability analysis, and gradient proofs are provided in Appendix
A
.
Theoretical Properties.
This formulation constructs a mapping
𝒮
​
𝒯
k
:
ℝ
n
→
(
0
,
1
)
n
\mathcal{ST}_{k}:\mathbb{R}^{n}\to(0,1)^{n}
satisfying three properties:
1.
Normalization: The output vector always sums to
k
k
, enforcing the budget constraint.
2.
Order Preservation:
x
i
>
x
j
⟹
𝒮
​
𝒯
k
​
(
𝐱
)
i
≥
𝒮
​
𝒯
k
​
(
𝐱
)
j
x_{i}>x_{j}\implies\mathcal{ST}_{k}(\mathbf{x})_{i}\geq\mathcal{ST}_{k}(\mathbf{x})_{j}
, ensuring prioritization of important tokens.
3.
Translation Invariance:
𝒮
​
𝒯
k
​
(
𝐱
+
c
)
=
𝒮
​
𝒯
k
​
(
𝐱
)
\mathcal{ST}_{k}(\mathbf{x}+c)=\mathcal{ST}_{k}(\mathbf{x})
. This decouples selection from absolute magnitude, stabilizing training.
Theoretical Unification.
Our framework bridges established selection mechanisms through a generalized perspective. A temperature parameter
τ
>
0
\tau>0
can be naturally introduced (via input scaling
𝐱
/
τ
\mathbf{x}/\tau
) to adjust the sharpness of the distribution. This reveals two critical limiting cases: the operator approximates to the standard Softmax function when
k
=
1
k=1
(at
τ
=
1
\tau=1
), and converges to the discrete Hard Top-
k
k
selection in the limit as
τ
→
0
+
\tau\to 0^{+}
.
3.3
LKV-H
: Learning Global Budget Allocation
A critical limitation of existing compression paradigms is their fragmented scope of budget allocation. Heuristic methods typically operate within restricted structural boundaries: methods like Ada-KV focus solely on
intra-layer
redistribution, while approaches like PyramidKV enforce fixed
inter-layer
decay patterns. Achieving a holistic allocation often requires combining multiple heuristics, which is suboptimal and complex.
In reality, the utility of attention heads is not confined by layer boundaries.
LKV-H
removes these constraints by formulating budget allocation as a
unified, global competition
. Instead of optimizing layer-wise or head-wise separately, we flatten the entire model’s attention structure into a single dimension, allowing every head to compete for the global memory capacity directly.
Head Embeddings and Scoring.
We assign a learnable embedding vector
𝐞
(
l
,
h
)
∈
ℝ
d
e
\mathbf{e}^{(l,h)}\in\mathbb{R}^{d_{e}}
to each KV head. A shared MLP maps these embeddings to scalar importance scores:
s
(
l
,
h
)
=
MLP
head
​
(
𝐞
(
l
,
h
)
)
.
s^{(l,h)}=\text{MLP}_{\text{head}}(\mathbf{e}^{(l,h)}).
Unlike statistical proxies (e.g., attention concentration) used in prior works, these scores quantify the intrinsic contribution of each head to the training objective.
Global 1D Competition.
Let
R
∈
(
0
,
1
)
R\in(0,1)
be the target global retention ratio.
The aggregate retention ratio (sum of ratios among all heads) is
R
agg
=
R
⋅
L
⋅
H
R_{\text{agg}}=R\cdot L\cdot H
.
Crucially, we bypass hierarchical rigidities by flattening the score tensor
𝐬
=
{
s
(
l
,
h
)
}
L
×
H
\mathbf{s}=\{s^{(l,h)}\}^{L\times H}
into a one-dimensional vector
𝐬
flat
∈
ℝ
L
​
H
\mathbf{s}_{\text{flat}}\in\mathbb{R}^{LH}
.
This formulation transforms allocation into a global competition, enabling
cross-layer budget transfer
: a critical head in the deepest layer can effectively claim capacity from a redundant head in the first layer, forcing resources to align strictly with information density rather than structural depth.
We then apply the Soft-TopK operator (with
τ
=
1
\tau=1
) to this global vector:
𝐫
flat
=
𝒮
​
𝒯
R
agg
​
(
𝐬
flat
)
,
where
​
∑
i
=
1
L
⋅
H
(
𝐫
flat
)
i
=
R
agg
.
\mathbf{r}_{\text{flat}}=\mathcal{ST}_{R_{\text{agg}}}(\mathbf{s}_{\text{flat}}),\quad\text{where}\;\;\sum_{i=1}^{L\cdot H}(\mathbf{r}_{\text{flat}})_{i}=R_{\text{agg}}.
By reshaping
𝐫
flat
\mathbf{r}_{\text{flat}}
back to
𝐫
∈
ℝ
L
×
H
\mathbf{r}\in\mathbb{R}^{L\times H}
, we obtain the specific retention ratio
r
(
l
,
h
)
∈
(
0
,
1
)
r^{(l,h)}\in(0,1)
for each head. This
flattened optimization
enables cross-layer resource transfer: the model can automatically discover complex patterns—such as allocating heavy budgets to middle-layer retrieval heads while sparsifying both initial and final layers—that rigid layer-wise heuristics can never approximate.
Zero-Overhead Budgeting at Inference.
Since the learned ratios
𝐫
\mathbf{r}
depend solely on static embeddings, they are pre-computed once and frozen. At inference step
t
t
, the discrete token budget for head
(
l
,
h
)
(l,h)
is simply
b
(
l
,
h
)
=
⌊
r
(
l
,
h
)
⋅
t
⌋
b^{(l,h)}=\lfloor r^{(l,h)}\cdot t\rfloor
, incurring zero runtime overhead. With the precise budget established, the remaining challenge is to select specific tokens, which we address next.
3.4
LKV-T
: Matrix-Free Intrinsic Token Selection
Having established the optimal capacity (budget) for each head via
LKV-H
, the framework must now determine the specific content (tokens) to retain. While prior methods like H2O and SnapKV rely on query-key attention scores to assess token utility, they suffer from a ”chicken-and-egg” problem: evaluating utility requires computing the heavy attention matrix that compression aims to avoid.
LKV-T
resolves this by introducing a
Matrix-Free
selection mechanism. We posit that a token’s utility is intrinsic to its latent features and can be predicted independently of the current query.
Head-Specific Intrinsic Scoring.
To capture the distinct sparsity patterns of different attention heads, we assign a unique, lightweight MLP to each head. For the
i
i
-th token in head
h
h
of layer
l
l
, we concatenate its key
𝐤
i
(
l
,
h
)
\mathbf{k}_{i}^{(l,h)}
and value
𝐯
i
(
l
,
h
)
\mathbf{v}_{i}^{(l,h)}
to predict an intrinsic importance score
u
i
u_{i}
:
u
i
(
l
,
h
)
=
MLP
token
(
l
,
h
)
​
(
[
𝐤
i
(
l
,
h
)
;
𝐯
i
(
l
,
h
)
]
)
.
u_{i}^{(l,h)}=\text{MLP}_{\text{token}}^{(l,h)}([\mathbf{k}_{i}^{(l,h)};\mathbf{v}_{i}^{(l,h)}]).
This scoring is
query-agnostic
, meaning the importance is derived solely from the KV states themselves, avoiding dependency on the current query
𝐪
t
\mathbf{q}_{t}
.
Hierarchical Application of Soft-TopK.
Note that the Soft-TopK operator here differs from its usage in
LKV-H
(Sec.
3.3
).
In
LKV-H
, the operator is used to
generate the retain ratios
𝐫
=
{
r
(
l
,
h
)
}
\mathbf{r}=\{r^{(l,h)}\}
for all heads.
Subsequently in
LKV-T
, we employ the operator to
select tokens
based on the allocated budget.
To enable joint optimization, we feed the continuous budget
b
(
l
,
h
)
=
r
(
l
,
h
)
⋅
t
b^{(l,h)}=r^{(l,h)}\cdot t
into the operator during training, allowing gradients to propagate from token selection to the budget allocation due to differentiability with respect to
b
b
.
We apply the discrete floor operation
b
(
l
,
h
)
=
⌊
r
(
l
,
h
)
⋅
t
⌋
b^{(l,h)}=\lfloor r^{(l,h)}\cdot t\rfloor
only at inference time.
Gumbel-Based Relaxation and Annealing.
A major challenge in learning binary masks is the discrepancy between the differentiable soft mask used during training and the discrete hard selection required for inference. To bridge this gap, we adopt a Gumbel-Noise relaxation combined with temperature annealing.
During
training
, to encourage exploration and differentiability, we inject Gumbel noise
𝐠
∼
Gumbel
​
(
0
,
1
)
\mathbf{g}\sim\text{Gumbel}(0,1)
into the scores and apply the Soft-TopK operator with a temperature parameter
τ
\tau
:
𝐦
~
=
𝒮
​
𝒯
b
​
(
𝐮
+
𝐠
,
τ
)
,
where
​
∑
i
=
1
t
m
~
i
=
b
.
\tilde{\mathbf{m}}=\mathcal{ST}_{b}(\mathbf{u}+\mathbf{g};\tau),\quad\text{where}\;\;\sum_{i=1}^{t}\tilde{m}_{i}=b.
Here,
𝐦
~
∈
(
0
,
1
)
t
\tilde{\mathbf{m}}\in(0,1)^{t}
represents the continuous relaxation of the retention mask. The temperature
τ
\tau
controls the sharpness of the distribution. We employ a
temperature annealing schedule
, gradually decaying
τ
\tau
from a high value (high randomness, soft selection) to a near-zero value (deterministic, hard selection) over the course of training. This strategy allows the model to explore the search space early on and converge to a discrete solution that closely mimics the inference behavior.
During
inference
, we remove the stochasticity and soft approximation. We perform a deterministic Hard Top-K selection on the raw scores
𝐮
\mathbf{u}
to retain exactly
b
b
tokens:
𝐦
=
TopK
​
(
𝐮
,
b
)
,
𝐦
∈
{
0
,
1
}
t
.
\mathbf{m}=\text{TopK}(\mathbf{u},b),\quad\mathbf{m}\in\{0,1\}^{t}.
Thanks to the annealing process, the distributional shift between the training mask
𝐦
~
\tilde{\mathbf{m}}
(at late stages) and the inference mask
𝐦
\mathbf{m}
is minimized.
3.5
Training Objective
Distillation Loss.
We train
LKV
via self-distillation while keeping the LLM backbone entirely
frozen
.
The Student (
S
S
, compressed) learns to mimic the Teacher (
T
T
, full-cache) by minimizing a joint objective that aligns both output distributions and intermediate representations:
ℒ
total
=
D
KL
(
P
T
∥
P
S
)
+
β
L
∑
l
=
1
L
∥
𝐇
T
(
l
)
−
𝐇
S
(
l
)
∥
2
2
\mathcal{L}_{\text{total}}=D_{\text{KL}}(P_{T}\parallel P_{S})+\frac{\beta}{L}\sum_{l=1}^{L}\|\mathbf{H}^{(l)}_{\text{T}}-\mathbf{H}^{(l)}_{\text{S}}\|_{2}^{2}
where
P
P
denotes output probabilities,
𝐇
(
l
)
\mathbf{H}^{(l)}
represents hidden states at layer
l
l
, and
β
\beta
balances the two terms.
Numerical Stability.
Standard
additive
attention masking (
Q
​
K
⊤
+
log
⁡
M
QK^{\top}+\log M
) introduces gradient singularities (
∇
M
∝
1
/
M
\nabla M\propto 1/M
) as masks approach zero. To ensure robust training, we implement a custom differentiable FlashAttention kernel. This kernel employs a
multiplicative
formulation that is algebraically equivalent to the standard attention but numerically stable even under BF16 precision (details in Appendix
B
).
