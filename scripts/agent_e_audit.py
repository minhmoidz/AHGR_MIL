import os
import csv
import numpy as np

def read_predictions(path):
    preds = {}
    if not os.path.exists(path):
        return preds
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            s_id = row["slide_id"]
            p = row.get("prob") if "prob" in row else row.get("probability")
            preds[s_id] = float(p)
    return preds

def main():
    base_dir = "results/candidate_e/multi_backbone"
    backbones = ["TransMIL", "DSMIL", "ACMIL"]
    variants = ["CE", "LS"]
    
    e1_md = "reports/audits/CANDIDATE_E_COVERAGE_20260729.md"
    e2_md = "reports/audits/CANDIDATE_E_DIVERGENCE_20260729.md"
    
    os.makedirs(os.path.dirname(e1_md), exist_ok=True)
    
    e1_lines = ["# Candidate E Coverage Audit", ""]
    e2_lines = ["# Candidate E Divergence Audit", ""]
    
    for bb in backbones:
        ce_path = os.path.join(base_dir, bb, "fold0", "CE", "predictions.csv")
        ls_path = os.path.join(base_dir, bb, "fold0", "LS", "predictions.csv")
        
        ce_preds = read_predictions(ce_path)
        ls_preds = read_predictions(ls_path)
        
        e1_lines.append(f"## Backbone: {bb}")
        e1_lines.append(f"- CE variant: {len(ce_preds)} predictions found.")
        e1_lines.append(f"- LS variant: {len(ls_preds)} predictions found.")
        
        if len(ce_preds) == 31 and len(ls_preds) == 31: # TCGA-ESCA fold0 test size is usually 31
            e1_lines.append("- Coverage looks complete for fold 0 test set.")
        else:
            e1_lines.append("- Coverage check: Need manual verification of cohort size.")
        e1_lines.append("")
        
        # E2 Divergence
        e2_lines.append(f"## Backbone: {bb}")
        if not ce_preds or not ls_preds:
            e2_lines.append("- Missing predictions to compute divergence.")
            e2_lines.append("")
            continue
            
        deltas = []
        common_slides = set(ce_preds.keys()).intersection(set(ls_preds.keys()))
        for s in common_slides:
            deltas.append(ce_preds[s] - ls_preds[s])
            
        if deltas:
            d_arr = np.array(deltas)
            e2_lines.append(f"- Compared {len(deltas)} common slides.")
            e2_lines.append(f"- Max Delta (CE - LS): {np.max(d_arr):.4f}")
            e2_lines.append(f"- Min Delta (CE - LS): {np.min(d_arr):.4f}")
            e2_lines.append(f"- Mean Delta: {np.mean(d_arr):.4f}")
            e2_lines.append(f"- Std Delta: {np.std(d_arr):.4f}")
        else:
            e2_lines.append("- No common slides found.")
        e2_lines.append("")
        
    with open(e1_md, "w") as f:
        f.write("\n".join(e1_lines))
        
    with open(e2_md, "w") as f:
        f.write("\n".join(e2_lines))

if __name__ == "__main__":
    main()
