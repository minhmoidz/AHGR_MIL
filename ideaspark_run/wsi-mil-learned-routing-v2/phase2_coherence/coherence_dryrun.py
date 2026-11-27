#!/usr/bin/env python3
"""Phase 2.3 coherence gate — T2 numeric dry-run + T3 degenerate probes + T4 gradient check + T5 naive comparison.
stdlib only. Implements the candidate's mechanism on a tiny instance (G=4, d=2, k=2, binary label, r=2 iterations, tau annealed 1.0->0.4).

Concrete instantiations of candidate symbols (the candidate leaves these open):
  - per-group base logits u_g (stand-in for the user pipeline's content-derived weight logits)
  - w_g(pi) = exp(u_g) / sum_j pi_j exp(u_j)   (per-group weight re-normalized over current soft survivors)
  - mu(pi)  = sum_g pi_g w_g(pi) h_g / sum_g pi_g w_g(pi)   (CSS survivor-conditioned mean)
  - pi_{-g} = zero g, renormalize over remaining survivors: pi_{-g,j} = pi_j / (1 - pi_g), pi_{-g,g}=0
  - soft top-k stand-in: sigmoid((s_g - s_kth)/tau) rescaled to sum k  (stand-in for Fast LapSum/DFTopK)
  - classifier C(mu) = <c, mu> + b ; loss = CE + lambda_budget*max(0,sum pi - k)^2
"""
import math, random

def softmax_weights(u, pi):
    Z = sum(pi[j]*math.exp(u[j]) for j in range(len(u)))
    return [math.exp(u[j])/Z for j in range(len(u))]

def mu(pi, u, H):
    w = softmax_weights(u, pi)
    d = len(H[0])
    num = [sum(pi[g]*w[g]*H[g][kk] for g in range(len(H))) for kk in range(d)]
    den = sum(pi[g]*w[g] for g in range(len(H)))
    return [n/den for n in num] if den != 0 else None

def pminus(pi, g):
    s = sum(pi) - pi[g]
    if s == 0:
        return None
    return [0.0 if j == g else pi[j]/s for j in range(len(pi))]

def norm2(v):
    return math.sqrt(sum(x*x for x in v))

def s_vec(pi, u, H):
    m = mu(pi, u, H)
    out = []
    for g in range(len(H)):
        pm = pminus(pi, g)
        if pm is None or m is None:
            out.append(float('nan'))
        else:
            mg = mu(pm, u, H)
            out.append(norm2([m[kk]-mg[kk] for kk in range(len(m))]))
    return out

def soft_topk(s, k, tau):
    t = sorted(s, reverse=True)[k-1]
    raw = [1.0/(1.0+math.exp(-(x-t)/tau)) for x in s]
    S = sum(raw)
    return [k*r/S for r in raw] if S > 0 else [0.0]*len(s)

def hard_topk(s, k):
    idx = sorted(range(len(s)), key=lambda i: -s[i])[:k]
    return [1.0 if i in idx else 0.0 for i in range(len(s))]

def selected(pi, tol=1e-3):
    return tuple(i for i,v in enumerate(pi) if v > tol)

# ---------------------------------------------------------------------------
print("="*78)
print("T2 INSTANCE: G=4 groups, d=2, k=2, binary label, r=2, tau 1.0->0.4")
print("="*78)
G = 4
H = [[1.0,0.0],[0.0,1.0],[0.8,0.9],[-0.5,0.2]]
u = [0.5, 0.2, -0.1, 0.0]
k = 2
tau_seq = [1.0, 0.4]

print("H =", H)
print("u (base logits) =", u)

# candidate's step-by-step execution
pi = [1.0]*G                      # pi_0 = ones (candidate leaves pi_0 undefined; all-survive is the only natural default)
print("\npi_0 =", pi, " (all groups survive initially)")
for t in range(2):
    s = s_vec(pi, u, H)
    print(f"  iter {t+1} (tau={tau_seq[t]}): s(pi) = {[round(x,4) for x in s]}")
    pi = soft_topk(s, k, tau_seq[t])
    print(f"            pi_{t+1}     = {[round(x,4) for x in pi]}   sum={sum(pi):.4f}   budget_penalty={max(0.0,sum(pi)-k)**2:.6f}")
s_final = s_vec(pi, u, H)
print("final s(pi_2) =", [round(x,4) for x in s_final])
print("final selected set (candidate, reading A: refine then hard top-k of s(pi_2)):", selected(hard_topk(s_final, k)))

# check budget regularizer
print("\nbudget-penalty over iterations:", end=" ")
for t in range(2):
    s = s_vec([1.0]*G, u, H)
    p = soft_topk(s, k, tau_seq[t])
    print(f"{max(0.0,sum(p)-k)**2:.6f}", end=" ")
print("(all ~0 because soft top-k is exact-budget by construction)")

# ---------------------------------------------------------------------------
print("\n" + "="*78)
print("T5 NAIVE COMPARISON  (my independent naive N2: leave-one-out under FULL set + hard top-k, no refinement, no differentiable relaxation)")
print("="*78)
s_naive = s_vec([1.0]*G, u, H)      # leave-soft-out under pi_0 = ones (full set)
naive_sel = selected(hard_topk(s_naive, k))
cand_sel_A = selected(hard_topk(s_final, k))           # reading A: inference refines then hard top-k
cand_sel_B = selected(hard_topk(s_naive, k))           # reading B: inference uses s(pi_0) directly
print("s(pi_0)=s(full set) =", [round(x,4) for x in s_naive])
print("naive N2 selection      =", naive_sel)
print("candidate (reading A)   =", cand_sel_A, "  equal to naive?", cand_sel_A == naive_sel)
print("candidate (reading B)   =", cand_sel_B, "  equal to naive?", cand_sel_B == naive_sel)

# ---------------------------------------------------------------------------
print("\n" + "="*78)
print("STRUCTURAL FIXED-POINT SCAN: across 3000 random instances, does the 2-iteration refinement")
print("EVER change the selected set relative to leave-one-out under the full set (reading A)?")
print("="*78)
random.seed(7)
changed = 0
change_details = []
N = 3000
for _ in range(N):
    G = random.randint(3, 8)
    d = random.randint(2, 4)
    H = [[random.uniform(-1,1) for _ in range(d)] for _ in range(G)]
    u = [random.uniform(-1,1) for _ in range(G)]
    k = random.randint(1, G)
    tau_seq = [1.0, 0.4]
    pi = [1.0]*G
    s0 = s_vec(pi, u, H)
    naive_sel = set(selected(hard_topk(s0, k)))
    p = pi
    for t in range(2):
        s = s_vec(p, u, H)
        p = soft_topk(s, k, tau_seq[t])
    s2 = s_vec(p, u, H)
    cand_sel = set(selected(hard_topk(s2, k)))
    if cand_sel != naive_sel:
        changed += 1
        if len(change_details) < 5:
            change_details.append((G, d, k, [round(x,4) for x in s0], [round(x,4) for x in s2], naive_sel, cand_sel))
print(f"instances where refinement changed the selected set: {changed}/{N}")
for det in change_details:
    print("  ", det)

# ---------------------------------------------------------------------------
print("\n" + "="*78)
print("T4 GRADIENT CHECK: does the CE loss gradient flow through top-k -> s -> aggregation weights w?")
print("="*78)
# re-initialize the T2 instance (the scan above reassigned H/u/k/G)
G = 4
H = [[1.0,0.0],[0.0,1.0],[0.8,0.9],[-0.5,0.2]]
u = [0.5, 0.2, -0.1, 0.0]
k = 2
tau_seq = [1.0, 0.4]
# finite-difference dL/d(logits u) through the full differentiable chain, at pi_0=ones
c = [1.0, -0.5]; b = 0.1
def logit_fn(pi, u, H):
    m = mu(pi, u, H)
    return sum(c[kk]*m[kk] for kk in range(len(m))) + b
def loss_fn(u, y=1.0):
    pi = [1.0]*G
    p = pi
    for t in range(2):
        s = s_vec(p, u, H)
        p = soft_topk(s, k, tau_seq[t])
    z = logit_fn(p, u, H)
    ce = -math.log(1.0/(1.0+math.exp(-y*z))) if y*z < 50 else (50 - y*z)
    pen = 0.1*max(0.0, sum(p)-k)**2
    return ce + pen
L0 = loss_fn(u)
eps = 1e-5
grad = []
for j in range(G):
    up = list(u); up[j] += eps
    um = list(u); um[j] -= eps
    grad.append((loss_fn(up)-loss_fn(um))/(2*eps))
print("dL/du (finite difference) =", [round(g,5) for g in grad])
print("|grad| =", round(math.sqrt(sum(g*g for g in grad)),5), " -> gradient flows through selection into w")

# ---------------------------------------------------------------------------
print("\n" + "="*78)
print("T3 DEGENERATE PROBES")
print("="*78)
# probe 1: G=1 (single group)
print("P1 G=1:", "mu(pi)=", mu([1.0], [0.0], [[1.0,0.0]]), " s_vec=", s_vec([1.0], [0.0], [[1.0,0.0]]),
      " -> s_g = ||mu - mu(pi_-g)|| needs pi_-g with EMPTY survivor set (0/0):", "DIV-BY-ZERO / NaN")
# probe 2: all-identical groups
print("P2 all-identical h:", "s_vec=", s_vec([1.0]*4, [0.5,0.2,-0.1,0.0], [[1.0,1.0]]*4),
      " -> all s_g = 0, ties at every threshold, selection arbitrary")
# probe 3: single-survivor pi
print("P3 single-survivor pi=[0,0,1,0]: s_vec ->", end=" ")
try:
    sv = s_vec([0.0,0.0,1.0,0.0], [0.5,0.2,-0.1,0.0], H)
    print([round(x,4) for x in sv])
except Exception as e:
    print(f"RAISES {type(e).__name__}: {e}  (pi_-g for the sole survivor has empty survivor set -> 0/0)")
# probe 4: ties in s_g
s_t = s_vec([1.0]*G, [0.0, 0.0, 0.0, 0.0], [[1.0,0.0],[0.0,1.0],[0.5,0.5],[0.5,0.5]])
print("P4 ties (u=0, symmetric h): s =", [round(x,4) for x in s_t], " -> ties resolved only by index order (arbitrary)")
