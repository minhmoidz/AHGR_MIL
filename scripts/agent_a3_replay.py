import csv
import glob
import os
import collections
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score, brier_score_loss, log_loss

def calculate_ece(y_true, y_prob, n_bins=10):
    bin_limits = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        bin_lower, bin_upper = bin_limits[i], bin_limits[i+1]
        if i == n_bins - 1:
            in_bin = (y_prob >= bin_lower) & (y_prob <= bin_upper)
        else:
            in_bin = (y_prob >= bin_lower) & (y_prob < bin_upper)
            
        count_in_bin = np.sum(in_bin)
        if count_in_bin > 0:
            prop_in_bin = count_in_bin / float(n)
            acc_in_bin = np.mean(y_true[in_bin])
            conf_in_bin = np.mean(y_prob[in_bin])
            ece += prop_in_bin * np.abs(acc_in_bin - conf_in_bin)
    return ece

def get_metrics(y_true, y_prob, y_pred):
    if len(np.unique(y_true)) < 2:
        return None
    acc = accuracy_score(y_true, y_pred)
    auroc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    nll = log_loss(y_true, y_prob, labels=[0,1])
    ece = calculate_ece(y_true, y_prob, 10)
    return {"Accuracy": acc, "AUROC": auroc, "AUPRC": auprc, "Brier": brier, "NLL": nll, "ECE10": ece}

def main():
    inventory_path = "reports/audits/CANDIDATE_A_PROVENANCE_INVENTORY_20260729.tsv"
    methods = {}
    with open(inventory_path, "r") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row["fold"] == "pooled" and row["dataset"] == "TCGA-ESCA":
                method = row["method"]
                preds = row["raw_prediction_path"].split(",")
                if preds and preds[0] != "MISSING":
                    methods[method] = preds

    # Report table values for comparison
    pooled_expected = {
        "Ours-GMMamba (v_temp2_cga_ls_cls)": {"Accuracy": 0.9423, "AUROC": 0.9749, "AUPRC": 0.9807, "ECE10": 0.0259, "NLL": 0.1946, "Brier": 0.0509},
        "MambaMIL (base)": {"Accuracy": 0.9231, "AUROC": 0.9394, "AUPRC": 0.9474, "ECE10": 0.0585, "NLL": 0.5304, "Brier": 0.0714},
        "TransMIL (base)": {"Accuracy": 0.9167, "AUROC": 0.9530, "AUPRC": 0.9376, "ECE10": 0.0655, "NLL": 0.4000, "Brier": 0.0687},
        "DSMIL (base)": {"Accuracy": 0.8910, "AUROC": 0.9594, "AUPRC": 0.9650, "ECE10": 0.0785, "NLL": 0.2979, "Brier": 0.0856},
        "ACMIL (base)": {"Accuracy": 0.8910, "AUROC": 0.9552, "AUPRC": 0.9622, "ECE10": 0.0307, "NLL": 0.2777, "Brier": 0.0829},
        "GMMamba (base)": {"Accuracy": 0.8654, "AUROC": 0.9342, "AUPRC": 0.9292, "ECE10": 0.1197, "NLL": 0.9969, "Brier": 0.1166},
        "IBMIL (base)": {"Accuracy": 0.8654, "AUROC": 0.9375, "AUPRC": 0.9569, "ECE10": 0.1859, "NLL": 0.4808, "Brier": 0.1449},
    }

    out_tsv = "reports/analyses/candidate_a/replay_metrics_20260729.tsv"
    out_md = "reports/audits/CANDIDATE_A_REPLAY_AUDIT_20260729.md"
    
    os.makedirs(os.path.dirname(out_tsv), exist_ok=True)
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    
    md_lines = ["# Candidate A Replay Audit", ""]
    
    tsv_rows = []
    
    results = {}
    
    for method, preds in methods.items():
        all_y_true = []
        all_y_prob = []
        all_y_pred = []
        
        fold_metrics = []
        for i, pred_path in enumerate(preds):
            if os.path.exists(pred_path):
                y_true = []
                y_prob = []
                y_pred = []
                with open(pred_path, "r") as f:
                    r = csv.DictReader(f)
                    for row in r:
                        y_true.append(int(row["label"]))
                        p = row.get("prob") if "prob" in row else row.get("probability")
                        pd = row.get("pred") if "pred" in row else row.get("prediction")
                        y_prob.append(float(p))
                        y_pred.append(int(float(pd)))
                
                all_y_true.extend(y_true)
                all_y_prob.extend(y_prob)
                all_y_pred.extend(y_pred)
                
                fm = get_metrics(np.array(y_true), np.array(y_prob), np.array(y_pred))
                if fm:
                    fm["method"] = method
                    fm["fold"] = str(i)
                    fold_metrics.append(fm)
                    tsv_rows.append(fm)
        
        pm = get_metrics(np.array(all_y_true), np.array(all_y_prob), np.array(all_y_pred))
        if pm:
            pm["method"] = method
            pm["fold"] = "pooled"
            tsv_rows.append(pm)
            results[method] = pm
            
        md_lines.append(f"## {method}")
        for fm in fold_metrics:
            md_lines.append(f"- Fold {fm['fold']}: Acc={fm['Accuracy']:.4f}, AUROC={fm['AUROC']:.4f}, AUPRC={fm['AUPRC']:.4f}, NLL={fm['NLL']:.4f}, Brier={fm['Brier']:.4f}, ECE={fm['ECE10']:.4f}")
        
        if pm:
            md_lines.append(f"- Pooled: Acc={pm['Accuracy']:.4f}, AUROC={pm['AUROC']:.4f}, AUPRC={pm['AUPRC']:.4f}, NLL={pm['NLL']:.4f}, Brier={pm['Brier']:.4f}, ECE={pm['ECE10']:.4f}")
            
            # Compare
            exp = pooled_expected.get(method)
            if exp:
                diffs = []
                for m in ["Accuracy", "AUROC", "AUPRC", "ECE10", "NLL", "Brier"]:
                    diff = abs(pm[m] - exp[m])
                    if diff > 1e-4:
                        diffs.append(f"{m} (replay {pm[m]:.4f} != expected {exp[m]:.4f})")
                if diffs:
                    md_lines.append(f"- **DISCREPANCY**: {', '.join(diffs)}")
                else:
                    md_lines.append("- **REPLAY_VERIFIED**: Matches reported values.")
        md_lines.append("")
        
    md_lines.append("## Pairwise Deltas vs Ours-GMMamba (v_temp2_cga_ls_cls)")
    ours = results.get("Ours-GMMamba (v_temp2_cga_ls_cls)")
    if ours:
        for method, pm in results.items():
            if method != "Ours-GMMamba (v_temp2_cga_ls_cls)":
                md_lines.append(f"### Ours vs {method}")
                for m in ["Accuracy", "AUROC", "AUPRC", "ECE10", "NLL", "Brier"]:
                    d = ours[m] - pm[m]
                    md_lines.append(f"- {m}: {ours[m]:.4f} - {pm[m]:.4f} = {d:+.4f}")
                md_lines.append("")

    with open(out_tsv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "fold", "Accuracy", "AUROC", "AUPRC", "Brier", "NLL", "ECE10"], delimiter="\t")
        writer.writeheader()
        writer.writerows(tsv_rows)
        
    with open(out_md, "w") as f:
        f.write("\n".join(md_lines))
        
    print(f"A3 audit saved to {out_tsv} and {out_md}")

if __name__ == "__main__":
    main()
