# Learning to Select, Not Relearn: Hard-Routed Mixtures of Reasoning LoRAs

paper_id: arxiv:2606.31413v2
tier: T3
source_used: html_arxiv
warning: none

## Intro

Large language models (LLMs) have demonstrated strong performance across diverse language understanding and reasoning tasks
Zhang et al. (2025a)
;
Zhang et al. (2025b)
;
Brown et al. (2020)
. However, adapting these models to specialized domains remains expensive because full fine-tuning requires substantial computation and access to training data. Parameter-efficient fine-tuning (PEFT) methods address this issue by modifying only a small subset of parameters
Houlsby et al. (2019)
. Among them, Low-Rank Adaptation (LoRA)
Hu et al. (2022)
is widely used because it adds lightweight trainable matrices while keeping the backbone frozen.
In practice, domain adaptation is often done independently, where different groups train LoRA adapters on their own datasets but cannot share the original data due to privacy or regulatory constraints. Instead, they may release only the trained LoRA modules. A natural goal is therefore to compose multiple independently trained LoRA experts into a single model that supports heterogeneous tasks. Mixture-of-Experts (MoE) architectures
Shazeer et al. (2017)
;
Fedus et al. (2022)
provide a natural mechanism for such modular reuse by routing each token to selected experts. However, when the goal is to reuse frozen independently trained LoRA adapters, directly applying standard soft MoE routing introduces a scale mismatch. LoRA modules are trained assuming a unit additive update, whereas MoE combines experts using routing weights. Soft routing, therefore, blends expert updates and changes the effective function applied by each adapter. For example, LoRA-Mixer
Li et al. (2025)
addresses this by retraining the adapters with auxiliary losses, but this increases trainable parameters, requires more data, and can alter the knowledge encoded in the original experts.
This challenge becomes more pronounced for instruction-tuned models with chain-of-thought (CoT) reasoning ability. Conventional fine-tuning encourages imitation of short answers and may weaken internal reasoning behavior in large models, while reinforcement learning from verifiable feedback (RLVF) can produce stronger reasoning experts by optimizing correctness rather than matching reference outputs
Shao and others (2024)
;
Guo et al. (2025)
. However, existing LoRA composition methods primarily focus on supervised multi-task fine-tuning and do not study the training and integration of experts in instruction-tuned models that exhibit CoT reasoning.
In this work, we propose
Hard-Routed MoR-LoRA
, a framework that separates reasoning acquisition from expert selection. First, domain-specific LoRA adapters are trained independently using RLVF to obtain reasoning. Then, the experts are frozen and integrated using a hard-routed mixture that selects exactly one expert per token through a straight-through estimator (STE). We distill reasoning traces from the experts and train only a shared lightweight router and a small attention adaptation using a small amount of data (1000 samples per dataset). Hard routing preserves the original LoRA assumption by applying each expert with unit scale, enabling modular composition without retraining the experts.
Experiments across five benchmarks and multiple model scales show that RLVF produces stronger reasoning experts for capable models, while conventional fine-tuning can degrade reasoning behavior in large instruction-tuned models. We further demonstrate that hard routing achieves comparable or better performance than soft-routing baselines in our setting while using substantially fewer trainable parameters and keeping the pretrained experts frozen. Analysis of routing probabilities reveals that normalized soft top-
k
k
mixtures implicitly behave like near hard top-1 selection, indicating that hard routing captures the intended behavior more directly.
Our contributions are summarized as follows:
•
We identify a scaling mismatch that arises when soft MoE routing is applied to independently trained frozen LoRA adapters, and we use hard unit-scale routing to preserve standalone expert application without retraining experts.
•
We introduce a two-stage framework that trains reasoning LoRA experts using RLVF and integrates them through distillation while keeping experts frozen.
•
We provide empirical evaluation across model scales and tasks showing improved performance and parameter efficiency.

## Method

We propose
Hard-Routed MoR-LoRA (Mixture of Reasoning LoRA)
, a plug-in framework that integrates multiple reasoning LoRA experts into a unified model while preserving the original LoRA assumption and maintaining sparse computation. The key idea is to decouple
reasoning acquisition
from
expert selection
. First, each LoRA adapter independently learns domain-specific reasoning behavior using RLVF
Shao and others (2024)
;
Guo et al. (2025)
. Then, the pretrained experts are combined through a hard-routed mixture in which only a lightweight router and a small attention adaptation are trained using supervised fine-tuning (SFT) on distilled reasoning traces.
The overall two-stage pipeline is illustrated in Figure
1
. Stage I trains reasoning experts independently, while Stage II integrates them into a shared model by learning which expert should be selected for each token.
Figure 1:
Overview of the proposed Hard-Routed MoR-LoRA framework.
The method follows a two-stage training pipeline.
Stage I (left):
Each LoRA adapter is independently trained on a specific domain using RLVF, producing a set of reasoning experts.
Stage II (right):
All pretrained experts are integrated into a shared model and kept frozen. A shared lightweight router and a small attention LoRA are trained using supervised fine-tuning on distilled reasoning traces collected from the experts.
During inference, the
router
selects a single expert per token, enforcing unit scaling and preserving the original LoRA assumption. STE enables gradients to propagate through the discrete routing decision by following the soft probabilities during the backward pass (dashed arrow).
4.1
Hard Mixture-of-LoRAs Architecture
Scale Mismatch in Soft LoRA Mixtures
From Eq.
1
, a pretrained LoRA expert is applied with unit contribution.
However, the standard MoE applies weighted combinations of multiple experts:
W
updated
=
W
pretrained
+
∑
i
=
1
k
ω
i
​
A
i
​
B
i
\displaystyle W_{\text{updated}}=W_{\text{pretrained}}+\sum_{i=1}^{k}\omega_{i}A_{i}B_{i}
(8)
where
ω
i
\omega_{i}
are routing probabilities, which change the magnitude of the update. Since each LoRA expert was trained assuming unit contribution, scaling by
ω
i
\omega_{i}
changes the effective adapter update used at integration time, creating a mismatch between standalone expert training and mixture usage. LoRA-Mixer compensates for this mismatch by further fine-tuning the adapters with preservation losses, aiming to limit deviation from the pretrained LoRA parameters.
Hard Routing with Straight-Through Estimator
To preserve the original LoRA assumption, the selected expert must be applied with unit scale. However, a softmax router produces continuous weights. In a top-1 soft-routing variant, one may first select the largest routing probability
p
j
p_{j}
and apply the selected expert as
p
j
​
E
j
​
(
x
)
p_{j}E_{j}(x)
. This remains differentiable with respect to the router logits, but it scales the selected LoRA update by
p
j
<
1
p_{j}<1
, violating the unit-scale application under which the expert was trained. Alternatively, one can normalize over the selected top-1 set to enforce unit contribution, giving
p
j
/
p
j
=
1
p_{j}/p_{j}=1
. However, this normalization is constant for any fixed selected expert and therefore provides zero gradient through the routing weight. The remaining dependence on the router is only through the discrete
arg
⁡
max
\arg\max
selection, which is non-differentiable. Therefore, a purely top-
1
1
soft-routing formulation cannot simultaneously guarantee unit-scale expert application and provide a useful gradient for learning the router.
Instead, we enforce
top-1 routing
via discrete expert selection. For a token
x
x
:
ℙ
\displaystyle\mathbb{P}
=
softmax
⁡
(
𝐆
⁡
(
x
)
)
\displaystyle=\operatorname{softmax}(\mathbf{G}(x))
(9)
j
\displaystyle j
=
arg
⁡
max
i
⁡
(
ℙ
i
)
\displaystyle=\arg\max_{i}(\mathbb{P}_{i})
(10)
This produces a one-hot routing decision. However, the
arg
⁡
max
\arg\max
operation is non-differentiable, preventing backpropagation through the router.
To enable training, we use the STE
Liu et al. (2023)
, which keeps the hard decision in the forward pass but approximates gradients using the soft probabilities in the backward pass:
Y
hard
=
one-hot
​
(
j
)
\displaystyle Y_{\text{hard}}=\text{one-hot}(j)
(11)
Y
=
SG
⁡
(
Y
hard
−
ℙ
)
+
ℙ
\displaystyle Y=\mathrm{SG}(Y_{\text{hard}}-\mathbb{P})+\mathbb{P}
(12)
where
SG
⁡
(
⋅
)
\mathrm{SG}(\cdot)
stops gradients. The forward pass uses the discrete routing vector
Y
hard
Y_{\text{hard}}
, while gradients propagate through
P
P
. The final output becomes
STE
⁡
(
x
)
=
∑
i
=
1
K
Y
i
​
E
i
​
(
x
)
=
E
j
​
(
x
)
\mathrm{STE}(x)=\sum_{i=1}^{K}Y_{i}E_{i}(x)=E_{j}(x)
(13)
which guarantees unit scaling of the selected LoRA expert while still allowing the router to be optimized via gradient descent.
Parameter Efficiency.
All pretrained experts remain frozen. A single linear router is shared across layers, and only a small LoRA module on attention layers is trainable during integration. The number of trainable parameters, therefore, does not grow with the number of experts while maintaining sparse computation.
4.2
Training
There are two stages in the training: As shown in the Fig
1
. In
Stage I:
we train domain-specific LoRA experts using RLVF
Shao and others (2024)
;
Guo et al. (2025)
. In
Stage II:
the LoRA adapters are frozen and we only train the router using SFT on distilled traces.
Stage I: Training Reasoning LoRA Experts
Each dataset trains one LoRA adapter independently. The adapters are optimized using RLVF with GRPO so that each expert specializes in domain-specific reasoning and produces CoT traces. After training, we obtain a set of reasoning experts:
{
E
1
,
E
2
,
…
,
E
K
}
\left\{E_{1},E_{2},\dots,E_{K}\right\}
Stage II: Mixture Integration via Distillation
Distillation Data Generation.
We query each trained expert with prompts from its domain and collect generated reasoning traces. A limited number of samples is sufficient to construct the SFT dataset, since the objective of this Stage is to learn the routing policy rather than to relearn reasoning ability. The reasoning knowledge is already encoded in the frozen experts, and therefore, the training data only needs to cover representative input patterns for correct expert selection.
Router and Attention Adaptation.
All experts remain frozen. We train
a shared linear router
, and
LoRA adapters on attention layers
using standard next-token likelihood on the distilled traces. The objective is to learn expert selection rather than relearn reasoning ability.
