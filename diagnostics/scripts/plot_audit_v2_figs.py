"""Render audit-v2 figures from CSVs produced by run_routing_audit_v2.py."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/minhtt/Gmmamba_ours/diagnostics/routing_oracle_audit_v2/figures"
os.makedirs(OUT, exist_ok=True)
ROOT = "/home/minhtt/Gmmamba_ours/diagnostics/routing_oracle_audit_v2"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "figure.dpi": 110})


def load(nm):
    return pd.read_csv(os.path.join(ROOT, nm))


# ---- fig1 intervention decision sensitivity ----
df = load("routing_interventions.csv")
block_order = ["identity", "learned", "permuted", "reversed", "random_m1"]
df = df[df["block"].isin(block_order)].copy()
res = []
for b in block_order:
    s = df[df.block == b]
    res.append(dict(
        block=b,
        n=len(s),
        acc=float((s["argmax"].values == s["y"].values).mean()),
        flip=float(s["flip_vs_full"].mean()),
        madm=float(np.abs(s["d_margin_pred"]).mean()),
    ))
res = pd.DataFrame(res)
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
axes[0].bar(res.block, res.acc, color="#4472C4")
axes[0].set_ylim(0, 1)
axes[0].set_title("Accuracy (argmax==y)")
axes[0].axhline(res[res.block == "learned"].acc.iloc[0], c="k", ls="--", lw=0.8)
axes[1].bar(res.block, res.flip, color="#ED7D31")
axes[1].set_title("Pred flip rate vs learned")
axes[2].bar(res.block, res.madm, color="#70AD47")
axes[2].set_title("Mean |Δmargin| vs learned")
for a in axes:
    a.tick_params(axis="x", rotation=30)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_interventions.png")
plt.close(fig)
print("fig_interventions", res.to_string(index=False))

# ---- fig2 correlations selector vs LOO upper bound ----
dfc = load("routing_correlations.csv")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
titles = {
    "rho_w_loo": "corr(AHGR weight, LOO)",
    "rho_ent_loo": "corr(entropy, LOO)",
    "rho_css_loo": "corr(CSS affinity, LOO)",
}
for ax, col, tt in zip(axes, ["rho_w_loo", "rho_ent_loo", "rho_css_loo"],
                       list(titles.values())):
    v = dfc[col].dropna().values
    ax.hist(v, bins=30, color="#9DC3E6", edgecolor="white")
    ax.axvline(0, c="k", lw=0.8)
    ax.set_title(f"{tt}\nmean rho={v.mean():+.3f} | coverage(|r|>=0.3)= "
                 f"{(np.abs(v) >= 0.3).mean():.1%}")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_correlations.png")
plt.close(fig)
print("fig_correlations done")

# fig3 css top-k ablation
dft = load("css_topk_ablation.csv")
dft = dft[dft.variant.isin(["TOP1", "TOP2", "TOP3", "BOTTOM1"])]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
pairs = [("cos_sf", "cos(sf_k, sf_full)"), ("d_margin_pred", "Δmargin vs full"),
         ("agree_full", "agreement with full")]
for ax, col, tt in zip(axes, [p[0] for p in pairs], [p[1] for p in pairs]):
    for v in ["TOP1", "TOP2", "TOP3", "BOTTOM1"]:
        s = dft[dft.variant == v][col].dropna().values
        if col == "agree_full":
            ax.bar(v, s.mean())
        else:
            ax.hist(s, bins=40, histtype="step", label=v, density=True, alpha=0.9)
    if col == "agree_full":
        ax.set_ylim(0, 1)
    ax.set_title(tt)
    ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/fig_css_topk.png")
plt.close(fig)
print("fig_css_topk done")

# fig4 oracle subgroup sufficiency
dfo = load("oracle_topk.csv")
variants = ["oracle_top1", "oracle_top2", "oracle_top3", "oracle_top5",
            "ahgr_top1", "css_top1", "random_top1"]
accs, nset = [], []
for v in variants:
    s = dfo[dfo.variant == v]
    accs.append(float(np.mean((s["m_true"].values > 0) == (s["y"].values == 1))))
    nset.append(len(s))
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.bar(range(len(variants)), accs, color="#70AD47")
ax.axhline(float(np.mean((dfo["m_true"].values > 0) == (dfo["y"].values == 1))),
           c="crimson", ls="--", lw=1, label="learned (all groups)")
ax.set_xticks(range(len(variants)))
ax.set_xticklabels(variants, rotation=26, ha="right")
ax.set_title("Oracle / AHGR / CSS / random sub-selection sufficiency")
ax.legend()
for i, n in enumerate(nset):
    ax.text(i, accs[i], f"n={n}", ha="center", va="bottom", fontsize=6)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_oracle.png")
plt.close(fig)
print("fig_oracle done")

# fig5 LOO heterogeneity
dh = load("group_heterogeneity.csv")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
axes[0].hist(dh["d_loo_true_max"].dropna(), bins=40)
axes[0].set_title("Max |Δm_true| when a group is left out")
axes[1].hist(dh["l1_top1"].dropna(), bins=40)
axes[1].set_title("Top-1 group share of L1 LOO spread")
fig.tight_layout()
fig.savefig(f"{OUT}/fig_group_het.png")
plt.close(fig)
print("fig_group_heterogeneity done")
print("ALL FIGURES DONE")