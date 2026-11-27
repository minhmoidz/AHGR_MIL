# TabPATE: Differentially Private Tabular In-Context Learning Without Public Data

paper_id: arxiv:2606.31474v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

\Acp
TFM enable accurate predictions on structured data via
ICL
(
ICL
): a small labeled dataset is placed in the model context and used to predict labels for new queries, without task-specific training
(
Hollmann et al., 2023
;
Hollmann et al., 2025
)
. This makes
TFM
appealing in domains such as healthcare and finance, where tabular data is common and labeled data is often scarce
(
Tran and Byeon, 2024
;
Kostrzewa et al., 2025
)
. However, the context records may contain private information.
We first verify that this concern is not merely hypothetical. In
ICL
, membership inference asks whether a target record was included in the private demonstration context. Adapting standard
MIA
(
Shokri et al., 2017
;
Carlini et al., 2022a
)
to tabular
ICL
, we find that prediction behavior reveals non-trivial information about context membership. Even a passive grey-box adversary obtains
9.9
%
9.9\%
TPR
(
TPR
) at
1
%
1\%
FPR
(
FPR
), while stronger active attacks can reach substantially higher leakage. These results motivate mechanisms that protect the in-context data itself, rather than only the pretraining data of the foundation model.
DP
(
DP
)
(
Dwork et al., 2006
)
provides a formal way to limit the influence of any individual private record. Yet standard DP training methods are not directly suited to tabular
ICL
.
DPSGD
(
DPSGD
)
(
Abadi et al., 2016
)
requires gradients and parameter updates, whereas
TFM
are used as frozen inference-time models.
PATE
(
PATE
)
(
Papernot et al., 2017
;
Papernot et al., 2018
)
, in contrast, is naturally compatible with
ICL
as private data can be split across teacher contexts, whose predictions are aggregated with calibrated noise. This idea underlies PromptPATE
(
Duan et al., 2023
)
in the language domain. Like all prior PATE-style methods, PromptPATE requires unlabeled public data from the target distribution for knowledge transfer. In sensitive tabular domains, such public in-distribution data is often unavailable.
We introduce
TabPATE
, a central-DP framework for tabular
ICL
that removes this public-data requirement. TabPATE partitions the private context across teacher
TFM
, queries them on synthetic tabular records, privately aggregates their votes using Confident-GNMax algorithm
(
Papernot et al., 2018
)
, and releases the resulting labeled synthetic records as a student context for privacy-preserving deployment. The key observation is that tabular domains differ from images and text: feature spaces are bounded, typed, and comparatively low-dimensional. Thus, useful teacher queries can be generated
without public examples
, either from a data-independent bounds-based prior or from a small DP release of marginal statistics. This yields a PATE-style defense for tabular
ICL
with no public in-distribution data.
We evaluate our TabPATE on standard tabular benchmarks and compare against non-private
ICL
, PromptPATE, query-time aggregation, and DP synthetic-data baselines. TabPATE preserves competitive utility at moderate privacy budgets while reducing
MIA
success close to random guessing. Our results suggest that public-data-free PATE-style knowledge transfer is a practical route to private deployment of
TFM
.
In summary, we make the following contributions:
1.
We adapt membership inference to tabular
ICL
and show that private context records leak through model predictions, motivating formal protection.
2.
We propose TabPATE, a central-DP PATE-style framework for tabular
ICL
that replaces public in-distribution transfer data with synthetic tabular queries.
3.
We evaluate TabPATE across tabular benchmarks, showing competitive utility at moderate privacy budgets and near-random membership inference success.

## Method

Before introducing TabPATE, we verify that private in-context records can leak through the predictions of a
TFM
. In standard training-based
MIA
, membership asks whether a record was used for training
(
Shokri et al., 2017
)
. In tabular
ICL
, the pretrained model is fixed; MIAs instead ask whether a target record was included in the private demonstration context used at inference time.
We consider adversaries along two axes:
output access
, where the model returns either labels only (black-box) or prediction probabilities (grey-box), and
context manipulation
, where the adversary is either passive or can inject additional examples into the context. This yields four threat models, detailed in
Section
A.1
. We adapt representative attacks to each setting: label-only perturbation
(
Choquette-Choo et al., 2021
)
, LiRA
(
Carlini et al., 2022a
)
, Brainwash-style context manipulation
(
Wen et al., 2024
)
, and LiRA with Truth Serum-style poisoning
(
Tramer et al., 2022
)
.
All attacks use the same LiRA-style calibration. For each target
x
q
x_{q}
, we sample shadow demonstration sets, half including and half excluding
x
q
x_{q}
, and extract an attack-specific signal
s
⁡
(
x
q
)
s(x_{q})
from the model output. We fit per-sample Gaussian IN and OUT distributions and score membership by the log-likelihood ratio
score
⁡
(
x
q
)
=
log
⁡
p
IN
​
(
s
​
(
x
q
)
)
p
OUT
​
(
s
⁡
(
x
q
)
)
.
\mathrm{score}(x_{q})=\log\frac{p_{\mathrm{IN}}(s(x_{q}))}{p_{\mathrm{OUT}}(s(x_{q}))}.
(1)
The attacks differ only in the signal: prediction stability under perturbations, logit-scaled confidence, number of mislabeled context copies required to flip the prediction, or confidence after poisoning.
Table 1
:
MIA success by threat model.
Mean over five datasets with 128 shadow demonstration sets. Attack success increases with adversary capability.
Attack
AUC
TPR@1%FPR
Perturbation (black-box, passive)
0.55
1.4%
LiRA (grey-box, passive)
0.73
9.9%
Brainwash (black-box, active)
0.81
29.7%
LiRA + Poisoning (grey-box, active)
0.96
75.4%
Table
1
shows that tabular
ICL
leaks membership information across all threat models. Even passive grey-box access yields a clear signal (
0.73
0.73
AUC,
9.9
%
9.9\%
TPR at
1
%
1\%
FPR). Active context manipulation substantially amplifies leakage: LiRA with poisoning reaches
0.96
0.96
AUC and
75.4
%
75.4\%
TPR at
1
%
1\%
FPR on average. More results are presented in
Appendix
A
. These results establish that using sensitive records directly as demonstrations creates measurable privacy risk, motivating the DP defense we introduce next.
