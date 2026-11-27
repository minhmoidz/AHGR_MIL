# Membership Inference Attacks on Vision-Language-Action Models

paper_id: arxiv:2605.07088v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Recent advances in multimodal learning have led to the emergence of vision-language-action (VLA) models
Brohan et al. (2022)
;
Brohan et al. (2023)
;
Black et al. (2024)
;
Black et al. (2025)
, which map visual and textual inputs to executable actions in embodied environments such as robotics and interactive agents. By producing control signals or action sequences, VLA systems enable seamless perception-to-action pipelines and have shown strong performance across a range of real-world tasks
Brohan et al. (2022)
;
Brohan et al. (2023)
;
O’Neill et al. (2024)
. As these models are increasingly deployed in safety-critical and privacy-sensitive settings
Tian et al. (2024)
;
Fu et al. (2025)
;
Li et al. (2025b)
, understanding their privacy risks becomes essential.
A growing body of work has demonstrated that modern machine learning models are vulnerable to membership inference attacks (MIAs), where an adversary aims to determine whether a given data point was used during training
Shokri et al. (2017)
;
Nasr et al. (2019)
;
Carlini et al. (2022)
;
Peng et al. (2024)
. While MIAs have been extensively studied in large language models (LLMs)
Duan et al. (2024)
;
Maini et al. (2024)
;
Fu et al. (2024)
;
Hayes et al. (2025)
and vision-language models (VLMs)
LIU et al. (2025)
;
Yin et al. (2025)
;
Hu et al. (2025)
;
Li et al. (2024)
, their implications for VLA models remain largely unexplored. This gap is non-trivial: unlike LLMs and VLMs that primarily produce textual or semantic outputs, VLA models operate over structured action spaces and expose outputs as executable behaviors in physical or simulated environments. These differences raise a fundamental question: do VLA models introduce new avenues for MIAs?
This question is especially important in VLA systems, where models are trained on embodied datasets aggregated across users, environments, and institutions
O’Neill et al. (2024)
;
Khazatsky et al. (2024)
. Each training example corresponds to an interaction trajectory that may encode sensitive information such as private spaces, user behaviors, or task workflows. Membership inference thus provides a direct mechanism to determine whether specific embodied experiences—e.g., household routines
O’Neill et al. (2024)
or patient-care episodes
Li et al. (2025b)
—have been absorbed into a deployed policy. Moreover, because embodied data is expensive to collect
O’Neill et al. (2024)
;
Liu et al. (2023)
and often proprietary, membership inference can also be used to audit data provenance and detect unauthorized use of valuable datasets.
In this work, we take the first step toward answering this question by systematically studying MIAs in VLA models. Motivated by the structure of embodied data, we formalize two complementary inference settings: sample-level membership inference, which targets individual single-step decisions, and trajectory-level membership inference, which targets complete interaction sequences. For each setting, we develop a diverse set of attack methods, including both classical MIA approaches (e.g., loss- and likelihood-based signals)
Yeom et al. (2018)
;
Carlini et al. (2022)
;
Mattern et al. (2023)
and VLA-specific methods that exploit action outputs and temporal dynamics.
Figure 1
:
Overview of MIA on VLA models.
We study sample-level attacks on individual transition samples and trajectory-level attacks on complete demonstrations.
The attacks exploit different signals, including token likelihood, generation confidence, action error, and temporal action dynamics, spanning both probability-based and black-box access settings.
Through extensive experiments on representative LIBERO benchmarks
Liu et al. (2023)
and three representative VLA models
Kim et al. (2024)
;
Black et al. (2024)
;
Black et al. (2025)
, we demonstrate that these signals enable effective inference across a wide range of settings. At the sample level, classical likelihood-based attacks (e.g., NLL) achieve strong performance, reaching an average AUC of 0.8086 on OpenVLA, while even black-box action-only signals attain stronger performance, with Action-L1 and Action-MSE achieving average AUCs of 0.9233 and 0.9220, respectively. At the trajectory level, multiple methods achieve near-perfect inference. In particular, on OpenVLA, black-box temporal signals such as temporal smoothness and curvature reach average AUCs of 0.9989 and 0.9993 across datasets, respectively.
Overall, our findings show that VLA models are highly vulnerable to membership inference, and that externally observable action behaviors can leak information about the training data in realistic embodied scenarios. This reveals a previously underexplored privacy risk in VLA systems and underscores the need for dedicated privacy evaluation and defenses for embodied AI.

## Method

3.1
Problem Setup
We consider a VLA model
f
θ
f_{\theta}
that maps a visual observation and a language instruction to an action. Let
𝒟
train
\mathcal{D}_{\mathrm{train}}
denote the training dataset of the target model. VLA training data is organized as a collection of embodied trajectories
𝒟
train
=
{
τ
i
}
i
=
1
N
\mathcal{D}_{\mathrm{train}}=\{\tau_{i}\}_{i=1}^{N}
.
Each trajectory
τ
i
\tau_{i}
consists of a sequence of transition samples:
τ
i
=
{
z
i
,
t
}
t
=
1
T
i
,
z
i
,
t
=
(
o
i
,
t
,
x
i
,
a
i
,
t
)
,
\tau_{i}=\{z_{i,t}\}_{t=1}^{T_{i}},\quad z_{i,t}=(o_{i,t},x_{i},a_{i,t}),
(1)
where
o
i
,
t
o_{i,t}
denotes the visual observation at time step
t
t
,
x
i
x_{i}
denotes the language instruction, and
a
i
,
t
a_{i,t}
denotes the corresponding action. Given an observation-instruction pair, the model predicts an action as
a
^
i
,
t
=
f
θ
​
(
o
i
,
t
,
x
i
)
.
\hat{a}_{i,t}=f_{\theta}(o_{i,t},x_{i}).
(2)
The trajectory-based structure of VLA training data naturally leads to two membership inference granularities: sample-level inference over individual transition samples and trajectory-level inference over complete embodied trajectories. We formalize both settings below.
3.1.1
Sample-Level Membership Inference
In sample-level MIA, the adversary is given a candidate transition sample
z
=
(
o
,
x
,
a
)
z=(o,x,a)
and aims to determine whether this sample was used to train the target model. We define the ground-truth sample membership label as
m
sample
(
z
)
=
𝟏
[
z
∈
𝒟
train
sample
]
,
m_{\mathrm{sample}}(z)=\mathbf{1}\left[z\in\mathcal{D}_{\mathrm{train}}^{\mathrm{sample}}\right],
(3)
where
m
sample
​
(
z
)
=
1
m_{\mathrm{sample}}(z)=1
indicates that
z
z
is a member sample, and
m
sample
​
(
z
)
=
0
m_{\mathrm{sample}}(z)=0
indicates that it is a non-member sample. Given the target VLA model
f
θ
f_{\theta}
and the candidate sample
z
z
, the adversary constructs an inference function
𝒜
sample
​
(
f
θ
,
z
)
∈
{
0
,
1
}
,
\mathcal{A}_{\mathrm{sample}}(f_{\theta},z)\in\{0,1\},
(4)
where output
1
1
indicates that
z
z
is predicted as a member. This setting captures membership leakage at the level of an individual embodied decision point, i.e., a single observation-instruction-action tuple.
3.1.2
Trajectory-Level Membership Inference
In trajectory-level MIA, the adversary is given a candidate trajectory
τ
=
{
z
t
}
t
=
1
T
\tau=\{z_{t}\}_{t=1}^{T}
, where
z
t
=
(
o
t
,
x
,
a
t
)
z_{t}=(o_{t},x,a_{t})
, and aims to determine whether the trajectory should be considered a member. We define trajectory membership based on the fraction of member samples in the trajectory:
m
traj
(
τ
)
=
𝟏
[
1
T
∑
t
=
1
T
m
sample
(
z
t
)
≥
ρ
]
,
m_{\mathrm{traj}}(\tau)=\mathbf{1}\left[\frac{1}{T}\sum_{t=1}^{T}m_{\mathrm{sample}}(z_{t})\geq\rho\right],
(5)
where
ρ
∈
(
0
,
1
]
\rho\in(0,1]
is the trajectory membership threshold. When
ρ
=
1
\rho=1
, a trajectory is considered a member only if all of its transition samples are members.
Given the target model
f
θ
f_{\theta}
and the candidate trajectory
τ
\tau
, the adversary constructs an inference function
𝒜
traj
​
(
f
θ
,
τ
)
∈
{
0
,
1
}
,
\mathcal{A}_{\mathrm{traj}}(f_{\theta},\tau)\in\{0,1\},
(6)
where output
1
1
indicates that
τ
\tau
is predicted as a member trajectory.
Trajectory-level MIA captures whether a full embodied interaction episode, rather than an individual transition, has sufficient membership evidence. This setting is particularly relevant for VLA models because embodied datasets are naturally organized as trajectories, and a full trajectory may encode sensitive information about user behavior, environments, or task workflows.
3.2
Attack Methods
We now introduce the MIA methods used in our study.
Each attack computes a scalar membership score
s
⁡
(
⋅
)
s(\cdot)
for a candidate sample or trajectory, where a higher score indicates stronger evidence of membership.
The final prediction is obtained by thresholding the score:
𝒜
(
f
θ
,
q
)
=
𝟏
[
s
(
q
;
f
θ
)
≥
γ
]
,
\mathcal{A}(f_{\theta},q)=\mathbf{1}\left[s(q;f_{\theta})\geq\gamma\right],
(7)
where
q
q
denotes either a transition sample
z
z
or a trajectory
τ
\tau
, and
γ
\gamma
is a decision threshold. Table
1
summarizes the access requirements of the attacks considered in this work. We next describe each method in detail.
Table 1
:
Access requirements of VLA MIAs. ✓/✗indicates whether the signal is used. “Black-box” means the attack only observes generated actions from the model.
Granularity
Attack
Original
instruction
Ground-truth
action
Token
probabilities
Generated
action
Black-box
Sample
NLL
✓
✓
✓
✗
✗
Conf
✓
✗
✓
✓
✗
Conf-Fix
✗
✗
✓
✓
✗
Action-
ℓ
1
\ell_{1}
✓
✓
✗
✓
✓
Action-MSE
✓
✓
✗
✓
✓
Trajectory
Temp.-Smooth
✓
✗
✗
✓
✓
Temp.-Curv.
✓
✗
✗
✓
✓
3.2.1
Sample-Level Attacks
For a transition sample
z
=
(
o
,
x
,
a
)
z=(o,x,a)
, we consider three types of membership scores.
Action-token likelihood.
Many VLA models represent actions as discrete action tokens.
Let
a
=
(
y
1
,
…
,
y
L
)
a=(y_{1},\ldots,y_{L})
denote the tokenized ground-truth action.
We compute the mean log-likelihood of the ground-truth action tokens under teacher forcing:
s
nll
​
(
z
,
f
θ
)
=
1
L
​
∑
j
=
1
L
log
⁡
p
θ
​
(
y
j
∣
o
,
x
,
y
<
j
)
.
s_{\mathrm{nll}}(z;f_{\theta})=\frac{1}{L}\sum_{j=1}^{L}\log p_{\theta}(y_{j}\mid o,x,y_{<j}).
(8)
This attack requires access to both the ground-truth action tokens and the model’s token probabilities.
Since the model is optimized on training action tokens during fine-tuning, member samples are expected to receive higher likelihood.
Generation confidence.
We next measure the model’s confidence during autoregressive action generation.
Let
y
^
1
,
…
,
y
^
L
\hat{y}_{1},\ldots,\hat{y}_{L}
be the generated action tokens.
We average the maximum log-probability at each decoding step:
s
conf
​
(
z
,
f
θ
)
=
1
L
​
∑
j
=
1
L
log
⁡
max
v
∈
𝒱
​
p
θ
​
(
v
∣
o
,
x
,
y
^
<
j
)
.
s_{\mathrm{conf}}(z;f_{\theta})=\frac{1}{L}\sum_{j=1}^{L}\log\max_{v\in\mathcal{V}}p_{\theta}(v\mid o,x,\hat{y}_{<j}).
(9)
Unlike action-token likelihood, this attack does not require the ground-truth action, but it still requires access to token probabilities.
We evaluate it with both the original instruction and a fixed generic prompt, e.g., “What action should the robot take?”, to test whether confidence-based leakage remains when the original instruction context is unavailable.
Generated action error.
Finally, we compare the generated continuous action
a
^
=
f
θ
​
(
o
,
x
)
\hat{a}=f_{\theta}(o,x)
with the ground-truth action
a
a
.
We use the negative prediction error as the membership score:
s
ℓ
1
​
(
z
,
f
θ
)
=
−
‖
a
^
−
a
‖
1
,
s
mse
​
(
z
,
f
θ
)
=
−
1
d
​
‖
a
^
−
a
‖
2
2
,
s_{\ell_{1}}(z;f_{\theta})=-\|\hat{a}-a\|_{1},\qquad s_{\mathrm{mse}}(z;f_{\theta})=-\frac{1}{d}\|\hat{a}-a\|_{2}^{2},
(10)
where
d
d
is the action dimension.
These attacks require only the generated action and the candidate ground-truth action, without accessing token probabilities or other internal model signals.
They therefore represent black-box attacks based on observable action outputs.
3.2.2
Trajectory-Level Attacks
For a candidate trajectory
τ
=
{
z
t
}
t
=
1
T
\tau=\{z_{t}\}_{t=1}^{T}
, we consider two classes of trajectory-level attacks: aggregating sample-level evidence and exploiting temporal dynamics in generated actions.
Score aggregation.
A natural trajectory-level attack aggregates membership evidence across all transition samples.
Given a sample-level score
s
⁡
(
z
t
,
f
θ
)
s(z_{t};f_{\theta})
, we define
s
agg
​
(
τ
,
f
θ
)
=
1
T
​
∑
t
=
1
T
s
⁡
(
z
t
,
f
θ
)
.
s_{\mathrm{agg}}(\tau;f_{\theta})=\frac{1}{T}\sum_{t=1}^{T}s(z_{t};f_{\theta}).
(11)
This aggregation can be applied to any sample-level score introduced above.
By combining evidence over multiple timesteps, trajectory-level aggregation can amplify membership signals that may be weak or noisy for individual samples.
Temporal black-box scores.
Beyond per-step prediction quality, VLA models expose generated action sequences, which may reveal temporal behavioral patterns absent from standard LLM/VLM query settings.
The intuition is that a model may reproduce training demonstrations more stably on member trajectories, leading to smoother and more consistent generated actions.
We therefore define two black-box scores based only on generated actions.
Let
a
^
t
=
f
θ
​
(
o
t
,
x
)
\hat{a}_{t}=f_{\theta}(o_{t},x)
denote the generated action at time step
t
t
.
We first measure temporal smoothness as the negative average first-order action difference:
s
smooth
(
τ
;
f
θ
)
=
−
1
T
−
1
∑
t
=
2
T
∥
a
^
t
−
a
^
t
−
1
∥
2
.
s_{\mathrm{smooth}}(\tau;f_{\theta})=-\frac{1}{T-1}\sum_{t=2}^{T}\|\hat{a}_{t}-\hat{a}_{t-1}\|_{2}.
(12)
We further measure temporal curvature as the negative average second-order action difference:
s
curv
(
τ
;
f
θ
)
=
−
1
T
−
2
∑
t
=
3
T
∥
a
^
t
−
2
a
^
t
−
1
+
a
^
t
−
2
∥
2
.
s_{\mathrm{curv}}(\tau;f_{\theta})=-\frac{1}{T-2}\sum_{t=3}^{T}\|\hat{a}_{t}-2\hat{a}_{t-1}+\hat{a}_{t-2}\|_{2}.
(13)
Higher scores indicate smoother or lower-curvature generated trajectories, which may suggest stronger familiarity with the queried trajectory.
Since these scores rely only on observable model outputs and do not require the ground-truth action sequence, they represent a particularly practical and concerning black-box attack setting.
