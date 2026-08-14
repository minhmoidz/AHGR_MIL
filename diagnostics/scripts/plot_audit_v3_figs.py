"""Render audit-v3 figures from CSVs produced by run_routing_audit_v3.py."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/minhtt/Gmmamba_ours/diagnostics/routing_oracle_audit_v3/figures"
os.makedirs(OUT, exist_ok=True)
ROOT = "/home/minhtt/Gmmamba_ours/diagnostics/routing_oracle_audit_v3"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "figure.dpi": 110})


def load(nm):
    return pd.read_csv(os.path.join(ROOT, nm))


# ---- fig1 signed correlation distributions (fix vs |rho|) ----
dfc = load("_raw_corr.csv")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
cols = [("rho_ahgr_signed", "AHGR weight"), ("rho_entropy_signed", "entropy"),
        ("rho_css_signed", "CSS affinity")]
for ax, (col, lab) in zip(axes, cols):
    v = dfc[col].dropna().values
    ax.hist(v, bins=40, color="#9DC3E6", edgecolor="white")
    ax.axvline(0, c="k", lw=0.8)
    ax.set_title(f"Signed corr({lab}, d_margin_true)\nmean={v.mean():+.3f} "
                 f"pos={np.mean(v>0):.1%} neg={np.mean(v<0):.1%}")
fig.tight_layout()
fig.savefig(f"{OUT}/signed_correlation_distributions.png")
plt.close(fig)
print("fig signed_correlation_distributions done")

# ---- fig2 direction vs magnitude ----
dm = load("direction_vs_magnitude_correlations.csv")
fig, ax = plt.subplots(figsize=(5.4, 3.2))
x = np.arange(len(dm))
ax.bar(x - 0.2, dm["absrho_signed"], 0.35, label="|signed rho|", color="#4472C4")
ax.bar(x + 0.2, dm["absrho_magnitude"], 0.35, label="abs-contribution rho", color="#ED7D31")
ax.set_xticks(x, dm["selector"])
ax.set_ylim(0, 1)
ax.set_title("Directional vs magnitude alignment with decision contribution")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/direction_vs_magnitude.png")
plt.close(fig)
print("fig direction_vs_magnitude done")

# ---- fig3 valid oracle top-k (label-independent) ----
dfv = load("oracle_topk_valid_metrics.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, met in zip(axes, ["auroc", "auprc"]):
    for v in ["oracle_support", "oracle_influence", "ahgr", "css"]:
        s = dfv[dfv.variant == v].sort_values("k")
        ax.plot(s["k"], s[met], marker="o", label=v, lw=1.2)
    ax.set_xlabel("k (groups kept)")
    ax.set_ylabel(met.upper())
    ax.set_title(f"Subset {met.upper()} (label-independent)")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/oracle_topk_valid.png")
plt.close(fig)
print("fig oracle_topk_valid done")

# ---- fig4 structural vs scalar ----
d = load("structural_vs_scalar_interventions.csv")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].barh(d["variant"], d["auroc"], color="#70AD47")
axes[0].set_title("AUROC vs structural / scalar selection")
axes[1].barh(d["variant"], d["flip_rate"], color="#ED7D31")
axes[1].set_title("Decision flip rate vs full model")
fig.tight_layout()
fig.savefig(f"{OUT}/structural_vs_scalar.png")
plt.close(fig)
print("fig structural_vs_scalar done")

# ---- fig5 patient-level effects ----
dp = load("patient_level_interventions.csv")
full = dp[dp.variant == "full"].iloc[0]["auroc"]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
dp = dp.sort_values("auroc")
ax.barh(dp["variant"], dp["auroc"], color="#4472C4")
ax.axvline(full, c="crimson", ls="--", lw=1, label=f"full AUROC={full:.4f}")
ax.set_xlabel("patient-level AUROC (mean-prob per patient)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/patient_level_effects.png")
plt.close(fig)
print("fig patient_level_effects done")

# ---- fig6 group contribution structure ----
dcon = load("_raw_con.csv")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
axes[0].hist(dcon["max_abs"].dropna(), bins=40)
axes[0].set_title("max |d_margin_true| per slide")
axes[1].hist(dcon["range_d"].dropna(), bins=40)
axes[1].set_title("range of LOO margins (heterogeneity)")
fig.tight_layout()
fig.savefig(f"{OUT}/group_contribution_structure.png")
plt.close(fig)
print("fig group_contribution_structure done")
print("ALL V3 FIGURES DONE")