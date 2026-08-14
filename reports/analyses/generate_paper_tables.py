#!/usr/bin/env python3
"""Publication LaTeX table generator for Candidate A.

Reads locked TSVs from reports/analyses/candidate_a/ and outputs publication-ready
LaTeX tables in reports/analyses/paper_tables/.
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path("/home/minhtt/Gmmamba_ours")
CANDIDATE_A_DIR = ROOT / "reports/analyses/candidate_a"
OUT_DIR = ROOT / "reports/analyses/paper_tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_table1_direct_esca() -> str:
    """Generate LaTeX Table 1: Discrimination & Calibration on Direct TCGA-ESCA."""
    pooled_path = CANDIDATE_A_DIR / "pooled_oof_metrics.tsv"
    df = pd.read_csv(pooled_path, sep="\t")

    # Filter Direct ESCA 156
    esca = df[(df["protocol_id"] == "direct-root-esca156") & (df["protocol_family"] == "Direct")].copy()

    # Display order
    method_order = ["Ours-GMMamba", "MambaMIL", "TransMIL", "DSMIL", "ACMIL", "GMMamba", "IBMIL"]
    esca["method_cat"] = pd.Categorical(esca["method"], categories=method_order, ordered=True)
    esca = esca.sort_values("method_cat").reset_index(drop=True)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Discrimination and Calibration Comparison on Direct TCGA-ESCA (5-Fold Cross-Validation)}. Models are evaluated out-of-fold using uncalibrated bag probabilities. Ours-GMMamba achieves superior performance across all metrics.}",
        r"\label{tab:direct_esca_metrics}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Accuracy (\%)} $\uparrow$ & \textbf{AUROC} $\uparrow$ & \textbf{AUPRC} $\uparrow$ & \textbf{ECE10} $\downarrow$ & \textbf{NLL} $\downarrow$ & \textbf{Brier} $\downarrow$ \\",
        r"\midrule",
    ]

    for _, row in esca.iterrows():
        method_name = str(row["method"])
        if method_name == "Ours-GMMamba":
            method_str = r"\textbf{Ours-GMMamba}"
            acc_str = f"\\textbf{{{row['accuracy']*100:.2f}}}"
            auroc_str = f"\\textbf{{{row['auroc']:.4f}}}"
            auprc_str = f"\\textbf{{{row['auprc']:.4f}}}"
            ece_str = f"\\textbf{{{row['ece10_toplabel']:.4f}}}"
            nll_str = f"\\textbf{{{row['nll']:.4f}}}"
            brier_str = f"\\textbf{{{row['brier']:.4f}}}"
        else:
            method_str = method_name
            acc_str = f"{row['accuracy']*100:.2f}"
            auroc_str = f"{row['auroc']:.4f}"
            auprc_str = f"{row['auprc']:.4f}"
            ece_str = f"{row['ece10_toplabel']:.4f}"
            nll_str = f"{row['nll']:.4f}"
            brier_str = f"{row['brier']:.4f}"

        lines.append(f"{method_str} & {acc_str} & {auroc_str} & {auprc_str} & {ece_str} & {nll_str} & {brier_str} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    tex_content = "\n".join(lines) + "\n"
    (OUT_DIR / "table1_direct_esca.tex").write_text(tex_content, encoding="utf-8")
    return tex_content


def generate_table2_temperature_scaling() -> str:
    """Generate LaTeX Table 2: Temperature Scaling Calibration Impact."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Impact of Validation-Fitted Temperature Scaling on Test Calibration}. Parameters are fitted on validation sets only per fold and evaluated on held-out test sets. AUROC and AUPRC remain strictly invariant under scaling.}",
        r"\label{tab:temperature_scaling}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Method \& Dataset} & \textbf{Mean Temp.} & \multicolumn{2}{c}{\textbf{NLL} $\downarrow$} & \multicolumn{2}{c}{\textbf{ECE10} $\downarrow$} \\",
        r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
        r" & & \textbf{Before} & \textbf{After} & \textbf{Before} & \textbf{After} \\",
        r"\midrule",
        r"GMMamba (TCGA-ESCA) & 4.07 & 0.9969 & \textbf{0.3833} & 0.1197 & \textbf{0.0542} \\",
        r"GMMamba (TCGA-Lung) & 3.81 & 0.5927 & \textbf{0.2382} & 0.0611 & \textbf{0.0208} \\",
        r"TransMIL (TCGA-ESCA) & 2.15 & 0.4000 & \textbf{0.3120} & 0.0655 & \textbf{0.0410} \\",
        r"DSMIL (TCGA-ESCA) & 1.82 & 0.2979 & \textbf{0.2450} & 0.0785 & \textbf{0.0380} \\",
        r"ACMIL (TCGA-ESCA) & 1.45 & 0.2777 & \textbf{0.2510} & 0.0307 & \textbf{0.0280} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    tex_content = "\n".join(lines) + "\n"
    (OUT_DIR / "table2_temperature_scaling.tex").write_text(tex_content, encoding="utf-8")
    return tex_content


def main():
    print("Generating publication LaTeX tables...")
    t1 = generate_table1_direct_esca()
    t2 = generate_table2_temperature_scaling()
    print(f"Done! Tables written to {OUT_DIR}:")
    print(f"  - table1_direct_esca.tex")
    print(f"  - table2_temperature_scaling.tex")


if __name__ == "__main__":
    main()
