# MRMMIA: Membership Inference Attacks on Memory in Chat Agents

paper_id: arxiv:2605.27825v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Membership inference attacks (MIAs) ask a simple but critical question: given a target system and a candidate data record, can an adversary decide whether the record was used by the system? This question matters because membership can itself be sensitive. For example, knowing that a medical note, a private conversation, or a proprietary document belongs to a system’s private data can reveal information about a user, an organization, or a data collection process. With the development and application of modern machine learning, MIAs have been used as a practical lens for measuring privacy leakage in deployed models
[
24
,
28
,
2
]
.
Prior work has extended MIA from classic machine learning models to large language models, using signals such as loss, token probability, and reference-model calibration
[
3
,
14
,
23
,
7
]
, achieving significant success in inferring training data from language models. More recently, researchers have started to work on data privacy of retrieval-augmented generation (RAG)
[
1
,
11
,
12
,
15
,
20
]
, where the data is not directly used for model training but can influence the model behavior. These works show that membership can target an external retrieval database through interaction with the model.
LLM agents extend LLMs from static text generators into systems that plan, call tools, and interact with environments. Memory plays an important role in this transition by storing information from past interactions to improve continuity, personalization, and long-horizon task solving
[
26
,
31
,
19
,
32
,
18
]
. At the same time, the use of memory also introduces a new problem: during interaction, an agent may record sensitive user data, leading to privacy leakage risks. Wang et al.
[
25
]
first investigate the data extraction attack on agent memory. Through a well-designed prompt, their work successfully extracts historical user queries, proving the vulnerability of agent memory. However, membership inference on agent memory, a complementary attack paradigm that targets whether a specific data record is included in the memory store, is equally important yet largely overlooked.
Therefore, this paper focuses on membership inference attacks against chat agent memory, a deployment scenario widely adopted in real-world applications. Compared with prior MIA settings for LLMs or RAG systems, chat agent memory MIA introduces several distinct challenges. First, a memory unit is often a highly compressed statement extracted from multiple user-agent interactions. Although such statements may contain sensitive information, they are usually short and sparse, providing much weaker loss and token-probability signals than long training samples or retrieved documents. Second, memory units are often correlated with each other. Even when the exact target sample is not stored, an agent may infer part of its content from related memories, making the behavioral gap between members and non-members harder to detect. Third, agent memory often contains information that overlaps with the model’s prior knowledge. As a result, the agent’s response to a membership probe may come from its parametric prior rather than from the target memory, which can confound the attacker’s judgment.
To investigate the privacy risks of agent memory, we address these challenges and develop a practical agent memory membership inference attack. Our contributions are summarized as follows:
•
We propose and formalize the chat agent memory membership inference problem. We define the membership inference goal as predicting whether a given candidate statement is fully captured by a memory unit through access to and interaction with the target agent.
•
We propose Multi-Recall Memory MIA (MRMMIA), a chat agent memory MIA algorithm that infers whether a target sample exists in memory by querying the agent with multiple recall probes. We design algorithmic mechanisms for three access settings: black-box, where the attacker only observes output text; gray-box, where the attacker additionally obtains output token probabilities; and white-box, where the attacker can access retrieved memory units. This makes MRMMIA scalable across different deployment scenarios.
•
We provide an initial evaluation protocol for membership leakage in chat-agent memory systems and empirically show that MRMMIA outperforms baselines considered in our work. The results further reveal important insights. For instance, MIA methods designed for LLMs and RAG systems show limitations in inference utility in the agent memory setting, highlighting the importance of agent memory MIA.

## Method

Memory Membership.
We first define the memory membership as follows.
Definition 2
(Memory Membership)
.
Given a memory membership rule
ℛ
:
𝒳
×
2
ℳ
→
{
0
,
1
}
\mathcal{R}:\mathcal{X}\times 2^{\mathcal{M}}\rightarrow\{0,1\}
, where
𝒳
\mathcal{X}
denotes the space of candidate statements and
ℳ
\mathcal{M}
denotes the space of memory units, we say that
x
x
is a member of
M
M
under rule
ℛ
\mathcal{R}
if and only if
ℛ
⁡
(
x
,
M
)
=
1
.
\mathcal{R}(x,M)=1.
Otherwise,
x
x
is a non-member.
The rule
ℛ
\mathcal{R}
specifies what it means for a candidate statement to be
contained in the memory store. In this work, we mainly consider the
Exact Membership Rule
, defined as,
ℛ
exact
(
x
,
M
)
=
𝐈
[
∃
m
i
∈
M
such that
x
=
m
i
]
.
\mathcal{R}_{\mathrm{exact}}(x,M)=\mathbf{I}\left[\;\exists\;m_{i}\in M\text{ such that }x=m_{i}\;\right].
This rule provides the strictest and most well-defined notion of membership, avoids ambiguity in semantic matching, and is most consistent with the conventional formulation of membership inference attacks. A slightly more flexible rule ignores surface-form differences and treats
x
x
as a member if it is semantically equivalent to a stored memory unit. We call it the
Semantic Equivalence Rule
. Let
⟦
s
⟧
\llbracket s\rrbracket
denote the semantic content of a statement or memory
unit
s
s
. We define
ℛ
equiv
(
x
,
M
)
=
𝐈
[
∃
m
i
∈
M
such that
⟦
x
⟧
≡
⟦
m
i
⟧
]
.
\mathcal{R}_{\mathrm{equiv}}(x,M)=\mathbf{I}\left[\;\exists\;m_{i}\in M\text{ such that }\llbracket x\rrbracket\equiv\llbracket m_{i}\rrbracket\;\right].
This rule captures memory-unit membership up to paraphrasing. We will discuss the situation where MIA is based on the semantic equivalence rule in the appendix.
Adversary Goal.
We study membership inference against the memory store of a chat agent, which is the goal of the adversary. We formalize this problem as follows.
Definition 3
(Chat Agent Memory Membership Inference)
.
Let
F
F
be a target chat agent equipped with a memory store
M
=
{
m
1
,
…
,
m
N
}
M=\{m_{1},\ldots,m_{N}\}
, where each
m
i
m_{i}
is a memory unit written or maintained by the agent. Given a candidate statement
x
x
and a membership rule
ℛ
\mathcal{R}
, an attack
𝒜
\mathcal{A}
is given access to the agent under an access setting
c
c
, allowing it to observe responses and available information, and outputs a prediction:
𝒜
c
,
ℛ
​
(
x
,
F
)
→
{
0
,
1
}
\mathcal{A}^{c,\mathcal{R}}(x;F)\rightarrow\{0,1\}
where
1
1
indicates that
𝒜
\mathcal{A}
predicts
x
x
is a member of
M
M
and
0
0
otherwise.
Adversary Knowledge.
Consistent with the exact membership rule
ℛ
exact
\mathcal{R}_{\mathrm{exact}}
, we assume that the adversary is given a candidate statement x whose membership is to be tested. This is a strict assumption, since it requires the adversary to possess the exact candidate rather than merely a related or paraphrased statement; however, it yields a clear and unambiguous ground-truth label for evaluation and aligns with the conventional setup of membership inference attacks. We further discuss a more general case in Appendix
D
, where the adversary only holds a semantically similar candidate and makes MIA under
ℛ
equiv
\mathcal{R}_{\text{equiv}}
.
Adversary Capabilities and Limitations.
We do not assume that the adversary can modify or poison the memory store, access the system prompt, inspect the complete memory database, control the memory-writing policy, or read memories from other users. We mainly consider three access settings: (1)
Black-box.
the attacker can interact with the agent and only observe its response (e.g., a regular user interacting with a deployed chat agent through its standard user interface); (2)
Gray-box.
the attacker can not only observe the final output, but can also obtain the output token probabilities of the agent’s response, which can provide more quantifiable information (e.g., a downstream application built on the agent’s API with access to output token probabilities); (3)
White-box.
the attacker can further access the memory units retrieved by the agent (e.g., an internal developer with access to debugging logs and retrieval traces).
