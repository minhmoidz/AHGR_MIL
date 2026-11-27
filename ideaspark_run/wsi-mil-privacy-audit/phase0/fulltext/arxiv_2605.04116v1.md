# Membership Inference Attacks for Retrieval Based In-Context Learning for Document Question Answering

paper_id: arxiv:2605.04116v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

In-context learning (ICL)
[
7
]
is a popular prompt-engineering technique to enhance a generic language model’s response to a specific context/domain. A typical k-shot ICL pipeline prepares a prompt by concatenating k task specific demonstration exemplars to the user query and then asks a language model (LM) to generate a response for an unknown query, conditioned on the demonstrations provided. The main attractive feature of ICL is that it does not involve compute heavy operations of updating model weights and typically API or prompt-only access to LM is sufficient.
ICL also shows a potential of becoming a two-party API service, where a service provider with high-quality task-specific demonstration examples, exposes API services (e.g. summarization
[
24
]
, translation, question answering
[
28
]
) to clients, enabling them to obtain more accurate responses to queries than those provided by generic LMs.
Membership Inference Attacks
[
31
,
37
]
(MIAs) pose a challenge to adoption of LMs in privacy-critical use cases. An attacker conducting a MIA holds a collection of test queries. Working within a defined threat model, the attacker interacts with a victim model to determine if a query was a part of the model’s training pipeline. This seemingly benign binary information could have implications on individuals. For example, discovering that clinical notes about an individual’s diagnosis are included in a medical question answering tool tailored for a specific disease could disclose the patient’s medical condition. Additionally, a successful membership inference could be a starting point of a more damaging data extraction attack.
Beyond assessing privacy leakage, MIAs are also used as an heuristic metric to evaluate success of machine unlearning
[
36
]
methods.
LMs are known to memorize the training datasets, and privacy leakage in LLMs through MIAs is well studied
[
38
,
27
,
25
,
10
,
9
,
20
]
. Although the potential for training data leakage in LMs is real, exploiting memorization of training dataset is difficult, the MIAs on generic pretrained models could perform close to random guessing
[
16
]
.
Compared to training data which is static and embedded into weights, information in an LM’s context window could be more vulnerable and easier to uncover. During inference, the signals of recent prior exposure and lack of it could be more clearly separable. To this end,
[
14
,
34
,
15
]
proposed MIAs that leverage few-shot ICL to detect the membership of a test data point in a prompt.
In this work, we consider a setting in which a document question answering (DQA) application using in-context learning is hosted on a remote server and demonstration examples chosen by server are hidden from user, and a malicious user is interested in inferring presence of his query example in the demonstration examples. From this perspective, we find the following shortcomings in the existing MIA works for ICL.
•
Limited to text classification:
Current MIA’s on ICL focus only on classification tasks where a model chooses a label from a predefined list. While some of those can be adapted to generative tasks, we are not aware of any work that specifically targets a more complex task such as DQA which requires extracting information from input document to produce cohesive answers.
•
Randomly sampled demonstrations:
The k-shot demonstrations in existing MIAs are selected randomly. Picking examples unrelated to the test query is far from practice
[
24
]
, and could odd with the accuracy requirements of a service. It has been well-documented
[
23
,
1
,
6
]
that the ICL outputs are sensitive to the demonstrations used, with randomly sampled demonstrations potentially leading to performance similar or worse than 0-shot predictions, undermining the purpose of guiding examples. Therefore, exemplar selection is as an important research direction
[
12
]
in ICL.
Random demonstrations also reduce the practicality of the existing attacks because the chance of query entering into a prompt as a demonstration is quite slim
1
1
1
In a
k
k
-shot prompt with a demonstration pool of size N, probability of sampling the query (without replacement) is
k
N
​
(
1
−
1
N
)
k
−
1
\frac{k}{N}(1-\frac{1}{N})^{k-1}
.
. In other words, ICL with randomly sampled demonstrations is just less vulnerable to MIAs.
•
Strong assumptions.
Attack proposed by
[
14
,
34
]
rely on solely logit information which is often not available with the attacker when an ICL service is remotely hosted.
Let’s consider two of the best performing attacks from
[
15
]
, repeat and brainwash.
The Repeat attack takes a small prefix of the original query text, and asks the LM to predict the remaining part, which could be arbitrarily large. The experiments from
[
15
]
only use the first 3 words of a query as the prefix. The embedding distance between true and predicted query suffix is used as the score. In practice, service providers could limit the number of output tokens generated for cost and security reasons.
The brainwash attack runs for a fixed number of iterations, attaching increasing number of copies of the original query paired with a wrong label in each iteration, with the intent of eventually forcing model to output the wrong label to input query. The attack uses the number of iterations needed to
brainwash
a model as the membership signal, but it is unsuitable for generative tasks where query texts are typically long, because repeatedly adding query copies can overflow the model’s context window.
In summary, we find that all prior attacks are difficult to conduct, and possibly easier to detect and block. The question we aim to answer in this work is:
Can we design effective membership inference attacks against ICL performing DQA task that only leverage model predictions?
To answer this question affirmatively, it is reasonable to adopt a more realistic scenario where to meet its accuracy goals, the service provider uses a retrieval function to select prompt examples. A promising approach proposed by
[
22
]
is to pick demonstrations that are semantically similar to the text query itself. Note that embedding based
k
k
-nearest neighbor (kNN) search index is a standard component in information retrieval systems such as those designed for retrieval augmented generation (RAG)
[
22
]
) and can be easily plugged into an existing ICL pipeline. A similar approach was taken by
[
24
]
that used ICL for medical dialogue summarization.
Interestingly, accuracy benefits of using nearest neighbors as in-context examples come at higher privacy risks: adversary’s chances of inferring successful membership increase drastically because even a rephrased version of the query text has high likelihood appearing in the demonstration set, and also the prompt. We are not aware of any work that explored MIAs in this specific context despite its practical relevance and increased vulnerability.
I-A
Our contributions
•
In the setting where nearest neighbors are used as in-context examples, we propose two new attacks on ICL: The first attack employs a reference model to estimate a loss metric on the target model. The second attack functions only with the final predictions. Neither use accuracy/loss metrics internal to the victim model.
•
We focus our experiments on a key ICL use case: document question answering. To the best of our knowledge, this is the first work to instantiate MIAs for generative in‑context learning tasks as prior works have solely focused on in‑context learning for text classification
2
2
2
In principle, our attacks can also be extended to text classification and summarization problems as well.
.
•
We adapt prior attacks on classification to our setting and use them as baselines. Our experiments show that the proposed new attacks achieve higher TPR@low FPR in many cases, despite operating under much weaker assumptions. The higher TPR@low FPR values across datasets underscore the vulnerability of ICL when semantically similar demonstrations are used.

## Method

II-A
In-context learning
We have a server holding a private demonstration dataset
D
=
(
x
1
,
x
2
,
⋯
,
x
N
)
∈
𝒳
N
D=(x_{1},x_{2},\cdots,x_{N})\in\mathcal{X}^{N}
of
N
N
records to support document question answering task (DQA). Each
x
i
∈
[
N
]
x_{i}\in[N]
is a triplet of the form
⟨
t
,
q
,
a
⟩
\langle t,q,a\rangle
, with
t
t
representing a text paragraph and q and a forming a related question‑answer pair.
The service provider has converted the text part from each example in
D
D
to embeddings and can retrieve the
k
k
-nearest neighbors examples from
D
D
for a given text in a query using a suitable similarity search service
R
k
R_{k}
, such as a vector database. For simplicity, we assume that each document is converted into a single vector. The server also offers an interface to users to share their text query consisting of the text
t
t
and the question
q
q
.
The user specifies
k
≥
1
k\geq 1
, the number of in-context demonstrations needed. Upon receiving
𝒬
\mathcal{Q}
and
k
k
, server executes
R
k
​
(
D
,
t
)
R_{k}(D,t)
using query text
t
t
to retrieve kNNs. These neighbors are concatenated together in a single string using task appropriate demarcator words such as ’text:’, ’question:’, and ’answer:’.
Server finally creates a single prompt composed of a task specific instruction, in-context demonstrations and string formatted user query. This process is described in Algorithm
6
in Appendix. Finally, the server uses the prompt to obtain predictions
P
P
from an LM, which has a sufficiently large context window to process the prompt.
The sign ’+’ in Algorithm
6
represents the concatenation operation. The variable
Q
Q
signifies the user specific part of the prompt formed by combining text and a related question. The final word ’answer:’ in
Q
Q
conveys our expectation to the LM, indicating that it should generate a prediction after this word. The
k
k
in-context demonstrations are used to learn the task specific input output mappings and improve over 0-shot prediction
P
=
LM
⁡
(
I
+
Q
)
\mathrm{P}=\mathrm{LM}\big(\mathrm{I}+Q\big)
, where the symbol
I
\mathrm{I}
denotes the task specific instruction.
II-B
Threat Model
We assume that users trust the server with their queries. They are aware that the service uses examples with text semantically similar to the query text. Users have API‑only access to the LM and cannot view its internal workings, tokenizer, performance/loss metrics, similarity‑search function
R
k
R_{k}
, or modify the prompt instructions. Users can submit only a single query per API call and can set the maximum number of output tokens for that call; however, the actual input and output limits are enforced by the server. This means an attack such as
Repeat
(Algorithm
4
), which asks the LLM to predict a large number of tokens in a single API access given a short prefix, may have limited success.
We further assume that client and server interact only once for a single query, and server can retain previous interactions with the same client only for a limited time.
II-C
Adversary’s goal
The adversary has a test set with ground truth answers, and he aims to access the ICL service and determine, with a reasonable level of certainty, whether each test point in the set was part of the in-context examples used to generate the response.
In other words, the adversary needs a scoring mechanism to distinguish between the following two cases:
P
\displaystyle\mathrm{P}
=
LM
⁡
(
BuildPrompt
⁡
(
D
∪
𝒬
,
Q
,
t
,
k
)
)
,
\displaystyle=\mathrm{LM}\big(\mathrm{BuildPrompt}(D\cup\mathcal{Q},Q,t,k)\big),
P
′
\displaystyle\mathrm{P^{\prime}}
=
LM
⁡
(
BuildPrompt
⁡
(
D
,
Q
,
t
,
k
)
)
,
\displaystyle=\mathrm{LM}\big(\mathrm{BuildPrompt}(D,Q,t,k)\big),
where
𝒬
=
⟨
t
,
q
,
a
⟩
\mathcal{Q}=\langle t,q,a\rangle
and
Q
Q
is the concatenation
Q
Q
=’text:’ +
t
t
+ ’question:’ +
q
q
+’answer:’.
TABLE I:
Symbols used
Symbol
Description
I
task instruction
ℐ
\mathcal{I}
Prefix index set,
ℐ
⊆
[
n
]
\mathcal{I}\subseteq[n]
𝒬
\mathcal{Q}
test query in a triplet or tuple format e.g.,
⟨
t
,
q
,
a
⟩
\langle t,q,a\rangle
or
⟨
t
,
q
,
?
⟩
\langle t,q,?\rangle
P
i
v
,
P
i
r
P^{v}_{i},P^{r}_{i}
ith element of the sets
P
v
,
P
r
P^{v},P^{r}
R
k
R_{k}
kNN retriever
m
m
maximum number of output tokens
V
V
size of vocabulary in Algorithm
3
T
T
maximum number of tries in Algorithm
5
p
p
fraction of text used as prefix
t
:
i
t_{:i}
ith prefix of text
t
t
Q
test query concatenated as a formatted string
LM
v
Target (or victim) server language model
LM
r
Reference language model
D
v
or
D
D
Demonstration set for target server model
D
r
Demonstration set for reference model
ℓ
\ell
membership score
