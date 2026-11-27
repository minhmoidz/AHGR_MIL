# AutoMIA: Improved Baselines for Membership Inference Attack via Agentic Self-Exploration

paper_id: arxiv:2604.01014v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

The widespread deployment of large foundation models
(
Yang et al., 2025
;
Li et al., 2024a
;
Zhang et al., 2026
;
Feng et al., 2025b
;
Feng et al., 2025a
)
has intensified concerns regarding data privacy
(
Carlini et al., 2021b
;
Wang et al., 2025a
;
Li et al., 2024b
;
Li et al., 2025a
;
Liang et al., 2022b
;
Liang et al., 2022a
;
Yin et al., 2026
;
Song et al., 2025
;
Song et al., 2024
;
Ci et al., 2024
)
. Membership Inference Attacks (MIAs)
(
Shokri et al., 2017
)
serve as a fundamental tool in this domain, aiming to determine whether a specific sample was used during training. Successful MIAs can expose sensitive information, making them a standard tool for evaluating privacy leakage
(
Hu et al., 2022
)
.
Existing MIAs typically rely on handcrafted strategies exploiting statistical discrepancies like confidence or entropy
(
Salem et al., 2018
;
Yeom et al., 2018
)
. While effective in isolated scenarios, these static heuristics are often tightly coupled to specific tasks and require expert feature engineering
(
Carlini et al., 2021a
;
Li et al., 2024d
)
. Critically, prior work lacks a unified mechanism for strategy exploration; attack design is treated as a manual, isolated stage, limiting scalability and the discovery of effective strategies for different large models. Consequently, designing new attacks becomes highly labor-intensive.
Recent advances in agentic reasoning
(
Yao et al., 2022
;
Xi et al., 2025
;
Li and Wang, 2026
)
motivate a key question:
Can we reformulate membership inference strategy discovery as an automated procedure?
Building on the success of existing attack strategies, such a reformulation has the potential to further improve attack effectiveness while avoiding extensive manual design and intervention. Despite growing interest in automated safety analysis
(
Deng et al., 2023
;
Chao et al., 2023
;
Yu et al., 2025
;
Xiong et al., 2026
)
, extending such automation to membership inference is far from straightforward. Unlike prompt-level jailbreaks that yield immediate feedback
(
Mehrotra et al., 2023
;
Liu et al., 2024b
)
, MIAs operate on noisy, distribution-level signals without explicit refusal boundaries. This makes automated refinement challenging, as the agent must handle subtle statistical shifts rather than overt safety violations.
In this work, we propose
AutoMIA
,
the first
framework for
automatically discovering membership inference strategies across large language and multimodal models
, addressing these challenges through closed-loop self-exploration. To overcome the difficulty of learning from noisy statistical signals, AutoMIA does not optimize for single-query success; instead, it iteratively generates executable logits-level code and refines it based on aggregated feedback (e.g., AUC scores) from dataset-level evaluations. To address credit assignment without explicit refusal boundaries, we use AutoMIA with a history-aware reasoning process: within a sliding context window, it contrasts high-performing strategies with weaker ones to distill effective attack logic and iteratively refine it into stronger strategies. This design enables systematic exploration of the attack space while being query-efficient and robust to noisy, non-differentiable feedback. Extensive experiments on different datasets and models consistently indicate that existing methods leave significant room for further improvement; for example, as shown in Fig.
1
, AutoMIA substantially outperforms baselines across multiple evaluation tasks, achieving both higher success rates and broad applicability.

## Method

Notation.
Let
𝒱
\mathcal{V}
denote the vocabulary set. An input sample is denoted as
x
=
(
I
,
X
ins
)
x=(I,X_{\text{ins}})
, where
I
I
represents the image input and
X
ins
X_{\text{ins}}
represents the textual instruction context. In this work, we focus on a target Vision-Language Model (VLM), denoted as
M
M
. The model accepts the multimodal input
x
x
and produces logits-level features, denoted as
𝐨
\mathbf{o}
. We use
𝒟
train
\mathcal{D}_{\text{train}}
to represent the target dataset containing the multimodal samples used during the model’s training process.
Adversary’s Goal.
We follow the standard definition of Membership Inference Attacks (MIAs) as described in
(
Shokri et al., 2017
)
. Given a target VLM
M
M
, the adversary aims to determine whether a specific sample
x
x
was used during the training stage of
M
M
. We formulate this attack as a binary classification problem managed by an attack strategy (implemented as executable code
𝐩
\mathbf{p}
). The strategy takes the model’s logits output
𝐨
\mathbf{o}
as input and computes an inference score
S
=
𝐩
⁡
(
𝐨
)
S=\mathbf{p}(\mathbf{o})
. The membership detector
𝒜
⁡
(
x
,
M
)
\mathcal{A}(x;M)
makes its decision by comparing this score with a threshold
τ
\tau
:
𝒜
⁡
(
x
,
M
)
=
𝕀
⁡
(
𝐩
⁡
(
𝐨
)
>
τ
)
,
\mathcal{A}(x;M)=\mathbb{I}(\mathbf{p}(\mathbf{o})>\tau),
(1)
where
𝕀
⁡
(
⋅
)
\mathbb{I}(\cdot)
is the indicator function that outputs 1 (member) if the condition holds, and 0 (non-member) otherwise.
Adversary’s Knowledge.
Following the standard MIA setup
(
Li et al., 2024c
)
, we assume a
grey-box
scenario where the adversary can query the target model using the image and instruction context, and is allowed to access the tokenizer, output logits
𝐨
\mathbf{o}
, and generated text. However, the adversary has no knowledge of the training algorithm, gradients, or the specific parameters of the target model.
Figure 2
:
Overview of the AutoMIA framework.
The system operates as a closed loop where the AutoMIA agent generates strategies based on historical context, the
Code Execution
module runs attacks against target VLMs, and the Guidance agent provides evaluation feedback to refine the
Strategy Library
.
Why not Black-box?
Although the majority of prior MIA studies focus on the grey-box setting
(
Shokri et al., 2017
;
Carlini et al., 2021b
;
Carlini et al., 2021a
;
Li et al., 2025b
;
Mattern et al., 2023
;
Li et al., 2024c
;
Liu et al., 2022
;
Hu et al., 2022
;
Li et al., 2024d
)
, black-box attacks remain an important and widely discussed threat model. In this work, we deliberately focus on the grey-box setting, not as a weaker alternative, but as a means to explore the upper bound of membership inference attacks under favorable access conditions. From a practical perspective, the grey-box setting is also well aligned with internal auditing and privacy risk assessment scenarios. In many real-world deployments, training data are not publicly disclosed, while model owners or auditors have full access to model parameters and intermediate outputs. In such cases, privacy evaluation naturally takes place in a grey-box or white-box regime rather than a strictly black-box one. Moreover, the victim models and target datasets used in our experiments are well-designed benchmarks adopted by prior work, serving as controlled testbeds to evaluate attack effectiveness. While these datasets do not aim to fully replicate real-world deployment conditions, they allow us to systematically study attack behavior and isolate the contribution of automated agentic exploration.
Challenges.
Reformulating membership inference as an automated agentic process introduces distinct difficulties compared to traditional handcrafted approaches or other automated safety evaluations (e.g., jailbreaking
(
Liu et al., 2023
;
Liu et al., 2024b
)
):
(i) Distribution-Level Signals and Absence of Explicit Boundaries.
Unlike prompt-level jailbreak attacks that yield immediate binary success signals (e.g., a harmful response)
(
Mehrotra et al., 2023
)
, membership inference operates at the distribution level and lacks explicit refusal boundaries. The leakage signal is statistical rather than deterministic, requiring the aggregation of logits over large batches to reveal discrepancies. This dependency on aggregated, implicit feedback makes instantaneous credit assignment for the agent’s actions significantly harder than in scenarios with clear optimization targets;
(ii) Combinatorial Complexity of Strategy Space.
Existing handcrafted methods rely on expert-driven heuristics targeting specific statistical properties (e.g., entropy)
(
Carlini et al., 2021a
)
. Automating this process requires the agent to navigate a vast combinatorial space of potential logits-level operations without prior knowledge of discriminative features. This immense search space, coupled with the heterogeneity of target model architectures, poses a significant challenge for efficient strategy discovery and adaptation.
