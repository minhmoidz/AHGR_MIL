# ADMIL: Attention-Distilled Multiple Instance Learning for Selective Foundation Model Inference in Pathology

paper_id: arxiv:2608.22066v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Pathology foundation models have become a standard source of tile-level representations for whole-slide image (WSI) analysis. A typical pipeline partitions each WSI into foreground tiles, embeds every tile with a foundation model encoder, and aggregates the resulting bag with attention-based multiple-instance learning (ABMIL)
(
10
;
3
;
14
;
5
;
13
;
20
;
22
)
. This paradigm has shown strong performance for a range of tasks, including metastasis detection, tumor subtyping, and histologic grading
(
3
;
12
;
1
;
2
;
6
)
. Its computational profile, however, is poorly matched to clinical deployment. A single WSI may contain thousands to tens of thousands of foreground tiles, so exhaustive foundation model inference can dominate latency, compute costs, and throughput.
This cost is particularly striking because trained ABMIL models rarely use all tiles equally. Their slide prediction is often supported by a highly concentrated attention distribution over a small subset of morphologically informative regions for the particular task. The expensive encoder is therefore applied broadly even though the final classifier concentrates on a narrow evidence set. This mismatch suggests a selective-compute strategy: use a cheap model to identify likely high-value tiles before invoking the expensive pathology foundation model.
We introduce Attention-Distilled Multiple Instance Learning (ADMIL), a framework to substantially reduce the inference cost of foundation model-based ABMIL while preserving performance. Given a trained ABMIL model, ADMIL first distills its attention distribution into a lightweight encoder, PriorNet, which is trained using KL divergence to predict the teacher-assigned attention weight for each tile. For a user-defined deployment budget
K
K
, a separate ABMIL is then trained using foundation model embeddings from only the
K
K
tiles receiving the highest PriorNet scores. At inference, PriorNet scores the full foreground pool, the foundation model embeds only the selected tiles, and the corresponding top-
K
K
ABMIL model produces the slide prediction.
This design differs from conventional model compression. PriorNet does not replace the foundation model or the ABMIL architecture; it gates access to the expensive encoder. It also differs from heuristic tissue filtering and random subsampling because the selection rule is distilled from task-specific teacher behavior. The resulting pipeline preserves the high-capacity representation where it matters while avoiding most foundation model evaluations elsewhere.
Our contributions are threefold:
•
We formulate attention distillation as a selective-compute policy for foundation model-based ABMIL and show that a lightweight PriorNet trained by KL divergence recovers useful teacher evidence.
•
Across BRACS, PANDA, and CAMELYON16, ADMIL matches the full-teacher headline performance at small tile budgets, avoiding
98.5
%
98.5\%
–
99.8
%
99.8\%
of foundation model tile embeddings and reducing model inference FLOPs by
98.3
%
98.3\%
–
99.6
%
99.6\%
.
•
We quantitatively and qualitatively evaluate tile selection fidelity, observing strong concordance between teacher- and student-selected tiles.

## Method

Figure 2:
Slide-level performance versus selected tile budget.
Columns correspond to CAMELYON16, PANDA, and BRACS. The top row reports each dataset’s primary metric and the bottom row its secondary metric. The black dotted line denotes full-teacher performance, which is compared to ADMIL, a random tile selector, and a top-
K
K
teacher oracle. The red dashed vertical line indicates the
K
K
value where ADMIL reaches teacher performance. The x-axis is logarithmic and reports both raw
K
K
and the corresponding mean foreground fraction. Error bars correspond to 95% confidence intervals.
Figure 3:
Teacher-support retrieval by PriorNet.
Values correspond to the fraction of the teacher top-
K
K
tiles found among the PriorNet top-
T
T
tiles, averaged across test slides within each dataset. Cells with
T
<
K
T<K
are masked. All panels use the same color scale.
Figure 4:
Example attention maps.
Each row contains a representative test slide from one dataset (left: CAMELYON16, right: PANDA). Panels show the WSI thumbnail, full-bag teacher attention, selected-bag student attention, and the top attended tiles.
Figure 5:
Sensitivity to the PriorNet supervision tile budget.
Each panel compares PriorNet models trained with 5%, 10%, or 20% of each slide’s foreground candidates. The black dotted line denotes the full-teacher reference. Error bars correspond to 95% confidence intervals. The 10% setting is the default used for main results; the other curves assess robustness to the supervision fraction.
Problem Setting and Full-Bag Teacher
A slide is represented by a foreground tile bag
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
, where
N
N
varies by slide. A frozen foundation model
f
θ
f_{\theta}
maps each tile to an embedding
z
i
=
f
θ
​
(
x
i
)
z_{i}=f_{\theta}(x_{i})
. The full-bag teacher computes attention logits
a
i
=
w
a
⊤
​
tanh
⁡
(
W
a
​
z
i
+
b
a
)
a_{i}=w_{a}^{\top}\tanh(W_{a}z_{i}+b_{a})
and normalized attention
α
i
=
exp
⁡
(
a
i
)
∑
j
=
1
N
exp
⁡
(
a
j
)
.
\alpha_{i}=\frac{\exp(a_{i})}{\sum_{j=1}^{N}\exp(a_{j})}.
The teacher slide representation is
h
=
∑
i
α
i
​
z
i
h=\sum_{i}\alpha_{i}z_{i}
, followed by a task head
g
ψ
​
(
h
)
g_{\psi}(h)
. The teacher is trained on the full foreground bag and then frozen. Its exported attention distribution provides tile-level supervision for PriorNet.
Attention Distillation with KL Divergence
PriorNet is a lightweight image-space model,
p
ϕ
p_{\phi}
,
that produces one scalar score
s
i
=
p
ϕ
​
(
x
i
)
s_{i}=p_{\phi}(x_{i})
per foreground tile. Scores are normalized across the slide:
q
i
=
exp
⁡
(
s
i
)
∑
j
=
1
N
exp
⁡
(
s
j
)
.
q_{i}=\frac{\exp(s_{i})}{\sum_{j=1}^{N}\exp(s_{j})}.
PriorNet is trained with the KL distillation objective,
ℒ
prior
=
D
KL
(
𝜶
∥
𝐪
)
=
∑
i
=
1
N
α
i
log
α
i
+
ϵ
q
i
+
ϵ
.
\mathcal{L}_{\mathrm{prior}}=D_{\mathrm{KL}}(\boldsymbol{\alpha}\,\|\,\mathbf{q})=\sum_{i=1}^{N}\alpha_{i}\log\frac{\alpha_{i}+\epsilon}{q_{i}+\epsilon}.
Rather than training PriorNet uniformly over all tiles, we use attention-guided sampling to increase the representation of highly attended tiles while reducing training cost. Specifically, for each dataset, we train on
Z
%
Z\%
of foreground tiles in the training set, distributed evenly across WSIs to target an equal number of tiles,
M
M
, per WSI. The retained tiles per WSI consist of the top
M
/
2
M/2
ranked by teacher attention and an additional
M
/
2
M/2
sampled from the remaining foreground pool. For the KL distillation loss, the teacher’s attention distribution is re-normalized over the sampled tiles. In the main experiments, we set
Z
=
10
%
Z=10\%
and additionally assess sensitivity using
Z
∈
{
5
,
20
}
%
Z\in\{5,20\}\%
. During evaluation, deployment, and top-
K
K
ABMIL training, PriorNet scores the complete foreground tile pool.
Top-
K
K
Selection and Selected-Bag ABMIL
Let
π
s
\pi_{s}
denote the permutation that orders PriorNet scores from largest to smallest. ADMIL selects
S
K
​
(
X
)
=
{
π
s
​
(
1
)
,
…
,
π
s
​
(
min
⁡
(
K
,
N
)
)
}
.
S_{K}(X)=\{\pi_{s}(1),\ldots,\pi_{s}(\min(K,N))\}.
Only selected tiles are embedded by the foundation model at inference:
z
i
=
f
θ
​
(
x
i
)
,
i
∈
S
K
​
(
X
)
.
z_{i}=f_{\theta}(x_{i}),\qquad i\in S_{K}(X).
A separate top-
K
K
ABMIL is trained under this selected-bag condition. For
i
∈
S
K
​
(
X
)
i\in S_{K}(X)
, it computes
ρ
i
=
w
b
⊤
​
tanh
⁡
(
W
b
​
z
i
+
b
b
)
,
β
i
=
exp
⁡
(
ρ
i
)
∑
j
∈
S
K
​
(
X
)
exp
⁡
(
ρ
j
)
,
\rho_{i}=w_{b}^{\top}\tanh(W_{b}z_{i}+b_{b}),\qquad\beta_{i}=\frac{\exp(\rho_{i})}{\sum_{j\in S_{K}(X)}\exp(\rho_{j})},
then forms
h
K
=
∑
i
∈
S
K
​
(
X
)
β
i
​
z
i
,
y
^
K
=
g
ω
​
(
h
K
)
,
h_{K}=\sum_{i\in S_{K}(X)}\beta_{i}z_{i},\qquad\hat{y}_{K}=g_{\omega}(h_{K}),
with optimization using the original slide-level task loss.
