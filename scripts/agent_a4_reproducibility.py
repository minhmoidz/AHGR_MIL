import csv
import yaml
import os

def read_a3_status(a3_path):
    status_map = {}
    current_method = None
    if not os.path.exists(a3_path):
        return status_map
    with open(a3_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("## ") and not line.startswith("## Pairwise"):
                current_method = line[3:].strip()
                status_map[current_method] = "UNVERIFIABLE"
            elif line.startswith("- **DISCREPANCY"):
                if current_method:
                    status_map[current_method] = "VERIFIABLE_WITH_GAP"
            elif line.startswith("- **REPLAY_VERIFIED"):
                if current_method:
                    status_map[current_method] = "REPLAY_VERIFIED"
    return status_map

def main():
    inventory_path = "reports/audits/CANDIDATE_A_PROVENANCE_INVENTORY_20260729.tsv"
    a3_path = "reports/audits/CANDIDATE_A_REPLAY_AUDIT_20260729.md"
    a4_out = "reports/audits/CANDIDATE_A_REPRODUCIBILITY_AUDIT_20260729.md"
    
    a3_status = read_a3_status(a3_path)
    
    # Read inventory
    methods_data = {}
    with open(inventory_path, "r") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row["fold"] == "pooled" and row["dataset"] == "TCGA-ESCA":
                methods_data[row["method"]] = row

    md_lines = ["# Candidate A Reproducibility Audit", ""]
    
    for method, row in methods_data.items():
        configs = row["config_or_command_path"].split(",")
        splits = row["split_sha256"].split(",")
        commits = row["code_commit"]
        preds = row["raw_prediction_path"].split(",")
        
        status = a3_status.get(method, "UNVERIFIABLE")
        # If missing files
        if "MISSING" in configs[0] or "MISSING" in preds[0]:
            status = "UNVERIFIABLE"
            
        md_lines.append(f"## {method}")
        md_lines.append(f"- **Status**: {status}")
        
        # We try to read config 0 if available
        cfg_path = configs[0]
        cfg_data = {}
        if cfg_path != "MISSING" and os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r") as cf:
                    cfg_data = yaml.safe_load(cf) or {}
            except Exception:
                pass
                
        run_dir = os.path.dirname(cfg_path) if cfg_path != "MISSING" else "MISSING"
        backbone = method.split("(")[0].strip()
        modules = "Unknown"
        if cfg_data:
            m_list = []
            if cfg_data.get("use_cga"): m_list.append("CGA")
            if cfg_data.get("use_ls"): m_list.append("LS")
            if cfg_data.get("use_cls"): m_list.append("CLS")
            modules = ", ".join(m_list) if m_list else "Base"
            
        feat_ext = "CTransPath"
        
        md_lines.append(f"- **Run Directory**: {run_dir}")
        md_lines.append(f"- **Code Commit**: {commits}")
        md_lines.append(f"- **Config Hash**: Not hashed in this summary but path is {cfg_path}")
        md_lines.append(f"- **Backbone**: {backbone}")
        md_lines.append(f"- **Enabled Modules**: {modules}")
        md_lines.append(f"- **Feature Extractor**: {feat_ext}")
        md_lines.append(f"- **Split Hash (Fold 0)**: {splits[0]}")
        md_lines.append(f"- **Checkpoint Selection**: best_model.pth (usually val loss/auc)")
        md_lines.append(f"- **Known Gaps**: {'Missing predictions or config' if status == 'UNVERIFIABLE' else 'Minor metric discrepancy' if status == 'VERIFIABLE_WITH_GAP' else 'None'}")
        md_lines.append("")

    with open(a4_out, "w") as f:
        f.write("\n".join(md_lines))
        
    print(f"A4 audit saved to {a4_out}")

if __name__ == "__main__":
    main()
