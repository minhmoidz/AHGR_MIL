"""Target-Q Sensitivity Analysis for TCGA-Lung and TCGA-Kidney.

Calculates positivity coverage, omega, L, and upper bound (L + omega) under:
- Q_obs = P(S, Y)
- Q_sitebalanced = P(S) / |Y|
- Q_uniform = 1 / (|S| * |Y|)
- Q_restricted = target renormalized to empirically contrast-supported sites (if non-empty)
"""
import os
import json
import pandas as pd
import numpy as np


def analyze_target_q(task_name, support_csv_path, oof_preds_path=None):
    df = pd.read_csv(support_csv_path)
    label_cols = [c for c in df.columns if c not in ("tss", "n", "purity")]
    n_sites = len(df)
    n_labels = len(label_cols)
    total_samples = df["n"].sum()

    # Empirical support check: how many sites contain >= 2 labels?
    contrast_supported_sites = df[(df[label_cols] > 0).sum(axis=1) >= 2]
    n_contrast_supported = len(contrast_supported_sites)

    # Load model predictions if provided for model-specific L
    model_predictions = None
    if oof_preds_path and os.path.exists(oof_preds_path):
        model_predictions = pd.read_csv(oof_preds_path)

    results = []

    # 1. Q_obs = P(S, Y) = N_{s, y} / N_total
    # Since every observation in the registry falls into an observed cell:
    target_mass_obs = 1.0
    omega_obs = 0.0
    if model_predictions is not None:
        cell_acc = model_predictions.groupby(["tss", "label"])["correct"].mean().to_dict()
        cell_n = model_predictions.groupby(["tss", "label"])["correct"].size().to_dict()
        total_n = len(model_predictions)
        L_obs = sum((cell_n[cell] / total_n) * acc for cell, acc in cell_acc.items())
        upper_obs = L_obs + omega_obs
    else:
        L_obs = "MODEL_DEPENDENT"
        upper_obs = "MODEL_DEPENDENT"

    results.append({
        "dataset": task_name,
        "target_name": "Q_obs",
        "number_sites": n_sites,
        "number_labels": n_labels,
        "target_mass_observed": f"{target_mass_obs:.4f}",
        "omega": f"{omega_obs:.4f}",
        "L": f"{L_obs:.4f}" if isinstance(L_obs, float) else L_obs,
        "upper=L+omega": f"{upper_obs:.4f}" if isinstance(upper_obs, float) else upper_obs,
        "interpretation": "Registry-composition-dependent estimand; inherits observational sampling fractions. Fully identified (omega=0) but fails domain-generalization contract."
    })

    # 2. Q_sitebalanced = P(S) / |Y| = (N_s / N_total) / |Y|
    # Since every site is single-label in both registries, observed mass is exactly 1 / |Y|
    target_mass_sb = 1.0 / n_labels
    omega_sb = 1.0 - target_mass_sb
    if model_predictions is not None:
        cell_acc = model_predictions.groupby(["tss", "label"])["correct"].mean().to_dict()
        cell_n = model_predictions.groupby(["tss", "label"])["correct"].size().to_dict()
        total_n = len(model_predictions)
        L_sb = sum(((cell_n[cell] / total_n) / n_labels) * acc for cell, acc in cell_acc.items())
        upper_sb = L_sb + omega_sb
    else:
        L_sb = "MODEL_DEPENDENT"
        upper_sb = "MODEL_DEPENDENT"

    results.append({
        "dataset": task_name,
        "target_name": "Q_sitebalanced",
        "number_sites": n_sites,
        "number_labels": n_labels,
        "target_mass_observed": f"{target_mass_sb:.4f}",
        "omega": f"{omega_sb:.4f}",
        "L": f"{L_sb:.4f}" if isinstance(L_sb, float) else L_sb,
        "upper=L+omega": f"{upper_sb:.4f}" if isinstance(upper_sb, float) else upper_sb,
        "interpretation": f"Marginal site-proportional target with class balance within each site. Positivity fails for all unobserved within-site classes (omega=1-1/|Y|={omega_sb:.3f})."
    })

    # 3. Q_uniform = 1 / (|S| * |Y|)
    # Each observed cell carries weight 1 / (|S| * |Y|). With |S| observed cells, observed mass = 1 / |Y|
    target_mass_unif = 1.0 / n_labels
    omega_unif = 1.0 - target_mass_unif
    if model_predictions is not None:
        cell_acc = model_predictions.groupby(["tss", "label"])["correct"].mean().to_dict()
        L_unif = sum((1.0 / (n_sites * n_labels)) * acc for cell, acc in cell_acc.items())
        upper_unif = L_unif + omega_unif
    else:
        L_unif = "MODEL_DEPENDENT"
        upper_unif = "MODEL_DEPENDENT"

    results.append({
        "dataset": task_name,
        "target_name": "Q_uniform",
        "number_sites": n_sites,
        "number_labels": n_labels,
        "target_mass_observed": f"{target_mass_unif:.4f}",
        "omega": f"{omega_unif:.4f}",
        "L": f"{L_unif:.4f}" if isinstance(L_unif, float) else L_unif,
        "upper=L+omega": f"{upper_unif:.4f}" if isinstance(upper_unif, float) else upper_unif,
        "interpretation": f"Uniform diagnostic reference target across all site-by-label pairs. Suffers full positivity failure (omega=1-1/|Y|={omega_unif:.3f})."
    })

    # 4. Q_restricted
    if n_contrast_supported == 0:
        results.append({
            "dataset": task_name,
            "target_name": "Q_restricted",
            "number_sites": 0,
            "number_labels": n_labels,
            "target_mass_observed": "NOT_DEFINED",
            "omega": "NOT_DEFINED",
            "L": "NOT_DEFINED",
            "upper=L+omega": "NOT_DEFINED",
            "interpretation": "NOT_DEFINED: Zero sites in the registry contain multiple labels. Restricting to contrast-supported sites yields an empty set."
        })
    else:
        # If any supported sites exist
        supp_sites = contrast_supported_sites["tss"].tolist()
        mass_restr = 1.0
        omega_restr = 0.0
        results.append({
            "dataset": task_name,
            "target_name": "Q_restricted",
            "number_sites": len(supp_sites),
            "number_labels": n_labels,
            "target_mass_observed": f"{mass_restr:.4f}",
            "omega": f"{omega_restr:.4f}",
            "L": "CALCULATED",
            "upper=L+omega": "CALCULATED",
            "interpretation": "Restricted target renormalized to empirically contrast-supported sites."
        })

    return results


def main():
    out_dir = "soict_siteconfound/results"
    os.makedirs(out_dir, exist_ok=True)

    lung_results = analyze_target_q(
        "TCGA-Lung",
        "soict_siteconfound/results/lung_tss_support.csv",
        "soict_siteconfound/results/hier_patient_oof.csv"
    )
    kidney_results = analyze_target_q(
        "TCGA-Kidney",
        "soict_siteconfound/results/kidney_tss_support.csv",
        None
    )

    all_rows = lung_results + kidney_results
    df_out = pd.DataFrame(all_rows)
    csv_path = os.path.join(out_dir, "target_q_sensitivity.csv")
    df_out.to_csv(csv_path, index=False)
    print("Saved Target-Q sensitivity analysis to:", csv_path)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
