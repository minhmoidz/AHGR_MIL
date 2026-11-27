# Fast LapSum: Exact Differentiable Top-k at Million Scale

paper_id: arxiv:2608.06912v1
tier: T3
source_used: html_arxiv
warning: none

## Intro

Sparse computation has become a principal approach to scaling neural networks. Mixture-of-experts models activate only a few experts, long-context models retain a limited set of tokens or memories, retrieval systems score millions of candidates and return only a small shortlist, and sparse attention or graph layers select only a small neighbourhood. These systems share a single operation, namely top-
k
k
selection, which converts a dense score vector into a sparse, lower-cost representational subset.
Yet that same operation is a persistent obstacle to end-to-end learning. Hard top-
k
k
yields the desired sparsity but almost no useful gradient through the decision boundary. Soft relaxations restore gradients, but often at the cost of dense matrices, transport solves, sorting-like complexity, or masks whose total mass is not directly controllable. For sparse neural systems, this is the wrong trade-off: a differentiable sparsifier that is itself expensive merely relocates the computational bottleneck.
We argue that differentiable top-
k
k
should be treated as a systems primitive. It should keep the exact budget of hard top-
k
k
, expose useful gradients, and run cheaply enough to be used within the training loop. This paper provides such a primitive by making the exact LapSum operator
[
21
]
GPU-native and million-scale. Given scores
r
=
(
r
1
,
…
,
r
n
)
∈
ℝ
n
r=(r_{1},\ldots,r_{n})\in\mathbb{R}^{n}
, budget
k
k
, and temperature
α
<
0
\alpha<0
, LapSum returns probabilities
p
i
=
σ
⁡
(
b
−
r
i
α
)
,
∑
i
=
1
n
p
i
=
k
,
p_{i}=\sigma\!\left(\frac{b-r_{i}}{\alpha}\right),\qquad\sum_{i=1}^{n}p_{i}=k,
(1)
where
σ
\sigma
is the Laplace CDF and the scalar threshold
b
b
enforces the
budget exactly. Previous GPU implementations solve for
b
b
by bisection, re-summing all
n
n
terms at every step. Our approach, which we call Fast LapSum, instead computes the entire threshold curve. Following an initial sorting step, a single stable prefix/suffix scan yields the curve; the threshold is then determined by an index lookup and a closed-form root calculation. The backward pass is an analytical vector-Jacobian product requiring a single reduction.
This changes the scale at which differentiable top-
k
k
can be used. The exact full-sort solver alone gives nearly two orders of magnitude speed-up over the per-query bisection baseline. For million-scale vectors, where even sorting becomes the bottleneck, we add a binomial order-statistic bracket that localizes the threshold, streams the full vector once, and sorts only the uncertain middle region. Below
10
6
10^{6}
scores the solver performs a full sort; above it, the bracket confines sorting to a narrow interval while still recovering the exact threshold
b
b
. A worst case may widen this interval, but the expected running time remains linear. The fast path stays in the low-millisecond band across the tested large-
n
n
range and is
5.6
×
5.6\times
faster than full sorting at
10
7
10^{7}
scores.
The attacked image
Where the budget goes
Figure 1
:
The Fast LapSum operator at work: a megapixel sparse adversarial attack. The red fox
after
our attack is visually unchanged, yet ConvNeXt-V2 misclassifies it: the exact-budget soft top-
k
k
perturbs the image by a
total
of only
∼
150
{\sim}150
fully-changed-pixel equivalents (
0.005
%
0.005\%
of
2.7
2.7
M pixels), concentrated on class-defining texture rather than scattered across the image. Below, the red box is enlarged on the left to a zoom of the eye, with the matching per-pixel change on the right (see
Sec.
6
).
Beyond microbenchmarks, the same operator applies to real tasks at full data scale. As a demanding test case, we build a million-coordinate sparse adversarial attack. The exact-budget soft top-
k
k
optimizes the allocation of a fixed perturbation constraint: remarkably, a soft mass equivalent to just
∼
600
{\sim}600
fully saturated pixels across
3.3
3.3
million coordinates (about
0.02
%
0.02\%
) suffices to induce misclassification in ConvNeXt-V2 (
Sec.
6
;
Fig.
1
shows the same attack on another image). As proof of concept that the operator drives a real million-scale model, we also build a differentiable megapixel image coder (
Sec.
6
) inside a genuine rate-distortion loop.
The practical consequence is that differentiable top-
k
k
no longer has to dominate the computation. In the regimes targeted by sparse models (routing, retrieval, and sparse fine-tuning), Fast LapSum is small enough to run as a component inside a much larger network instead of as an expensive relaxation wrapped around it. The exact budget is preserved throughout (
∑
i
p
i
=
k
\sum_{i}p_{i}=k
for every score distribution), which matters whenever the budget is a real capacity: expert slots, memory entries, retrieval candidates, active weights. Here, we focus on the operator and its speed.
The most closely related concurrent work is DFTopK
[
25
]
, which likewise targets linear-time differentiable top-
k
k
, but derives a closed-form threshold by
relaxing
the normalization constraint
∑
i
p
i
=
k
\sum_{i}p_{i}=k
. We demonstrate that this trade-off is unnecessary: our formulation achieves linear complexity while preserving the exact normalization. Our operator outperforms their reported baseline and maintains a flat scaling profile three orders of magnitude beyond their largest tested size (Supplementary Material, Sec. 8).
Our contributions are:
•
Fast LapSum, an exact-budget, linear-time differentiable top-
k
k
operator.
To our knowledge, this is the first GPU solver to achieve linear post-sorting work while strictly preserving the unrelaxed constraint
∑
i
p
i
=
k
\sum_{i}p_{i}=k
. It retains LapSum’s closed-form vector-Jacobian product, and so removes any need for biased surrogates such as hard masking or straight-through estimators.
•
A probabilistic bracketing pipeline for million-scale vectors.
A kernel-noised subsample localizes the threshold, a single streaming pass retains only the uncertain middle band, and a verification step certifies the exact bracket before the closed-form LapSum solution, keeping expected work linear even where sorting alone would dominate.
•
Evidence that the operator is a negligible cost at scale, on benchmarks and real tasks.
The dispatched solver stays in the low-millisecond band out to
10
8
10^{8}
scores, orders of magnitude faster than previous exact implementations; and the same operator drives two full-scale, end-to-end systems, a million-coordinate sparse adversarial attack and a differentiable megapixel image coder in a genuine rate-distortion loop.

## Method

Section
3
reduced LapSum to a single task, finding the scalar threshold
b
b
. If all scores are sorted, the original LapSum algebra finds
b
b
exactly by scanning the sorted curve and solving a local closed-form equation (see Supplementary Material). At the million-scale, however, sorting the whole vector becomes inefficient because the threshold is local. Scores far below the threshold remain inactive, while scores far above it are active, and neither group needs to be ordered internally.
Fast LapSum’s large-
n
n
solver therefore separates the broad threshold localization from its exact determination. First, we localize
b
b
probabilistically from a small sample of kernel-noised scores. Then we perform a forward pass of the full vector once, keeping only the ambiguous middle band, and applying the exact LapSum solver within that band. Sampling is not used to approximate the output mask; it only identifies where the exact computation is required, so the final operator still satisfies
∑
i
p
i
=
k
\sum_{i}p_{i}=k
.
This turns the usual global-sort bottleneck into a bracketed selection problem. If an interval
[
a
L
,
a
R
)
[a_{L},a_{R})
contains the true threshold
b
b
, then almost all scores can be collapsed into two exact tail summaries. For
α
<
0
\alpha<0
, scores below
a
L
a_{L}
and above
a
R
a_{R}
stay on fixed branches of the Laplace CDF for every
b
∈
[
a
L
,
a
R
)
b\in[a_{L},a_{R})
. Their entire contribution is represented by two stable sums,
S
~
L
=
∑
r
i
<
a
L
e
(
a
L
−
r
i
)
/
α
,
S
~
R
=
∑
r
i
≥
a
R
e
(
r
i
−
a
R
)
/
α
.
\tilde{S}_{L}=\sum_{r_{i}<a_{L}}e^{(a_{L}-r_{i})/\alpha},\qquad\tilde{S}_{R}=\sum_{r_{i}\geq a_{R}}e^{(r_{i}-a_{R})/\alpha}.
(7)
Because all exponents are non-positive, the summation is numerically stable without a log-sum-exp stabilization step. The only values requiring exact ordering are the scores in the middle set
M
=
{
r
i
:
a
L
≤
r
i
<
a
R
}
M=\{r_{i}:a_{L}\leq r_{i}<a_{R}\}
, see
Fig.
3
.
Score
Rank / Count
L
L
M
M
R
R
tail sum
S
~
L
\tilde{S}_{L}
tail sum
S
~
R
\tilde{S}_{R}
sort only
M
M
|
M
|
∼
n
2
/
3
|M|\sim n^{2/3}
K
K
noised samples
two order statistics
[
a
L
,
a
R
)
[a_{L},a_{R})
a
L
a_{L}
b
b
a
R
a_{R}
Figure 3
:
The sampled order statistics define thresholds
a
L
a_{L}
and
a
R
a_{R}
around the threshold
b
b
. These thresholds partition the samples into subsets
L
L
,
M
M
, and
R
R
. The tails
L
L
and
R
R
are aggregated into
S
~
L
\tilde{S}_{L}
and
S
~
R
\tilde{S}_{R}
, whereas only the middle subset,
M
=
{
r
i
:
a
L
≤
r
i
<
a
R
}
M=\{r_{i}:a_{L}\leq r_{i}<a_{R}\}
, is sorted and used by the exact solver.
Small-Sample Guarantee.
The bracket is not selected heuristically; it is exactly the probabilistic counterpart of the threshold construction described in
Sec.
3
. For
α
<
0
\alpha<0
,
σ
⁡
(
(
b
−
r
i
)
/
α
)
=
Pr
⁡
(
r
i
+
ε
≥
b
)
\sigma((b-r_{i})/\alpha)=\Pr(r_{i}+\varepsilon\geq b)
with
ε
∼
Laplace
⁡
(
0
,
|
α
|
)
\varepsilon\sim\mathrm{Laplace}(0,|\alpha|)
. If
Y
=
r
I
+
ε
Y=r_{I}+\varepsilon
and
I
I
is uniform on
{
1
,
…
,
N
}
\{1,\dots,N\}
, then
LapSum
⁡
(
b
)
=
N
\mathrm{LapSum}(b)=N\,
and
Pr
⁡
(
Y
≥
b
)
=
k
\Pr(Y\geq b)=k
. Therefore
b
b
is the
q
=
(
N
−
k
)
/
N
q=(N-k)/N
quantile of the kernel-noised mixture
Y
Y
.
We enclose that quantile using standard order statistics. We draw
K
K
kernel-noised samples
y
s
=
r
i
s
+
ε
s
y_{s}=r_{i_{s}}+\varepsilon_{s}
and sort them. The number of samples at or below the true threshold,
#
​
{
s
:
y
s
≤
b
}
\#\{s:y_{s}\leq b\}
, follows exactly
Binomial
⁡
(
K
,
q
)
\mathrm{Binomial}(K,q)
, so two sampled order statistics bracket
b
b
:
a
L
\displaystyle a_{L}
=
y
(
j
)
,
a
R
=
y
(
l
)
,
\displaystyle=y_{(j)},\qquad a_{R}=y_{(l)},
(8)
j
\displaystyle j
=
⌊
K
​
q
−
z
​
K
​
q
​
(
1
−
q
)
⌋
,
\displaystyle=\big\lfloor Kq-z\sqrt{Kq(1-q)}\big\rfloor,
l
\displaystyle l
=
⌈
K
​
q
+
z
​
K
​
q
​
(
1
−
q
)
⌉
,
\displaystyle=\big\lceil Kq+z\sqrt{Kq(1-q)}\big\rceil,
with
Pr
⁡
(
a
L
≤
b
<
a
R
)
≥
1
−
2
​
Φ
​
(
−
z
)
\Pr(a_{L}\leq b<a_{R})\geq 1-2\Phi(-z)
. Crucially, this step requires no auxiliary LapSum evaluations; the bracket is derived directly from a pair of perturbed sample values. While this establishes a formal guarantee under standard i.i.d. assumptions, our highest performance implementation relies on systematic sampling (combining a strided memory view with pre-computed kernel noise). We adopt a conservative
z
=
5.16
z=5.16
. The validated path explicitly checks the endpoints and widens the bracket when this empirical fast path fails to locate
b
b
. Once the bracket is fixed, the threshold is found by the same closed-form LapSum scan now restricted to the middle interval. Supplementary Material gives the statement and the proof.
Cost and Validation.
The result is that the task of sorting the whole vector reduces to an inner sort over the uncertain boundary band. Because the expected rank-width of the bracket is
𝒪
⁡
(
N
/
K
)
\mathcal{O}(N/\sqrt{K})
, balancing the
𝒪
⁡
(
K
​
log
⁡
K
)
\mathcal{O}(K\log K)
sample sort cost with that of the middle band yields
K
≈
N
2
/
3
K\approx N^{2/3}
and
|
M
|
≈
N
2
/
3
|M|\approx N^{2/3}
. The optional certification pass evaluates
LapSum
⁡
(
a
L
)
\mathrm{LapSum}(a_{L})
and
LapSum
⁡
(
a
R
)
\mathrm{LapSum}(a_{R})
exactly and checks
LapSum
⁡
(
a
R
)
≤
k
≤
LapSum
⁡
(
a
L
)
\mathrm{LapSum}(a_{R})\leq k\leq\mathrm{LapSum}(a_{L})
. In case of failure, the bracket is widened iteratively. After a small number of failures, the algorithm falls back to the trivial global bounds. Thus Fast LapSum’s hybrid design takes the optimistic path of an approximate solver, while the verified path guarantees exactness at the cost of a single auxiliary forward pass. This is what makes Fast LapSum a practical million-scale primitive: the exact scan is preserved, but its cost is confined to the bracketed band.
N
N
Full Sort (ms)
↓
\downarrow
Bracket (ms)
↓
\downarrow
Speedup
↑
\uparrow
1
×
10
6
1{\times}10^{6}
0.41
0.64
0.6
×
0.6\times
3
×
10
6
3{\times}10^{6}
1.71
0.60
2.9
×
2.9\times
1
×
10
7
1{\times}10^{7}
6.43
1.15
5.6
×
5.6\times
3
×
10
7
3{\times}10^{7}
20.1
2.55
7.9
×
7.9\times
1
×
10
8
1{\times}10^{8}
99.0
5.23
19
×
19\times
Table 2:
Large-
N
N
summary (
B
=
1
B{=}1
,
k
=
N
/
16
k{=}N/16
,
α
=
−
1
\alpha{=}-1
, RTX 5060).
“Full sort” is the compiled
𝒪
⁡
(
N
)
\mathcal{O}(N)
post-sort branch (the path plotted
below the crossover in
Fig.
4
); “bracket” is the sampled
fast path at
z
=
5.16
z{=}5.16
. The operator dispatches to whichever
branch is cheaper (
bold
): full sort below
N
≈
1.5
×
10
6
N{\approx}1.5{\times}10^{6}
, the
bracket above. The bracket’s advantage is thus realised only past the crossover,
growing to
19
×
19\times
at
10
8
10^{8}
while keeping the dispatched solver under
5.5
5.5
ms
where the full-sort branch already needs
∼
100
{\sim}100
ms.
The same dispatch extends across three further orders of magnitude in
N
N
(
Tab.
2
). The official LapSum release
[
21
]
follows the full-sort
𝒪
⁡
(
N
​
log
⁡
N
)
\mathcal{O}(N\log N)
pattern and reaches
≈
2.9
{\approx}2.9
s at
N
=
3.2
×
10
7
N{=}3.2{\times}10^{7}
. Fast LapSum’s compiled full-sort branch runs the same size in
∼
20
{\sim}20
ms, a
∼
140
×
{\sim}140\times
speedup from reducing the post-sort work to
𝒪
⁡
(
N
)
\mathcal{O}(N)
. The bracketed branch sorts only the
𝒪
⁡
(
N
2
/
3
)
\mathcal{O}(N^{2/3})
uncertain middle: it stays near half a millisecond through
3
×
10
6
3{\times}10^{6}
, holds at
1
1
–
2.5
2.5
ms out to
3
×
10
7
3{\times}10^{7}
, and reaches
≈
5
{\approx}5
ms at
10
8
10^{8}
, up to
𝟏𝟐𝟎𝟎
×
\mathbf{1200\times}
faster than the official release (full comparison in Supplementary Material).
