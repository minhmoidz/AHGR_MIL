import yaml
import hashlib
import os
import subprocess
import csv

def get_sha256(path):
    if not path or not os.path.exists(path):
        return "MISSING"
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return "ERROR"

def get_git_commit(path):
    if not path or not os.path.exists(path):
        return "MISSING"
    try:
        cwd = os.path.dirname(os.path.abspath(path))
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL).decode('utf-8').strip()
        return commit
    except Exception:
        return "UNKNOWN"

def main():
    manifest_path = "reports/analyses/candidate_a_manifest.yaml"
    output_path = "reports/audits/CANDIDATE_A_PROVENANCE_INVENTORY_20260729.tsv"
    
    with open(manifest_path, "r") as f:
        manifest = yaml.safe_load(f)
        
    pooled_values = {
        "Ours-GMMamba (v_temp2_cga_ls_cls)": {"Accuracy": "0.9423", "AUROC": "0.9749", "AUPRC": "0.9807", "ECE10": "0.0259", "NLL": "0.1946", "Brier": "0.0509"},
        "MambaMIL (base)": {"Accuracy": "0.9231", "AUROC": "0.9394", "AUPRC": "0.9474", "ECE10": "0.0585", "NLL": "0.5304", "Brier": "0.0714"},
        "TransMIL (base)": {"Accuracy": "0.9167", "AUROC": "0.9530", "AUPRC": "0.9376", "ECE10": "0.0655", "NLL": "0.4000", "Brier": "0.0687"},
        "DSMIL (base)": {"Accuracy": "0.8910", "AUROC": "0.9594", "AUPRC": "0.9650", "ECE10": "0.0785", "NLL": "0.2979", "Brier": "0.0856"},
        "ACMIL (base)": {"Accuracy": "0.8910", "AUROC": "0.9552", "AUPRC": "0.9622", "ECE10": "0.0307", "NLL": "0.2777", "Brier": "0.0829"},
        "GMMamba (base)": {"Accuracy": "0.8654", "AUROC": "0.9342", "AUPRC": "0.9292", "ECE10": "0.1197", "NLL": "0.9969", "Brier": "0.1166"},
        "IBMIL (base)": {"Accuracy": "0.8654", "AUROC": "0.9375", "AUPRC": "0.9569", "ECE10": "0.1859", "NLL": "0.4808", "Brier": "0.1449"},
    }

    method_map = {
        "GMMamba-base": "GMMamba (base)",
        "MambaMIL-base": "MambaMIL (base)",
        "TransMIL-base": "TransMIL (base)",
        "DSMIL-base": "DSMIL (base)",
        "ACMIL-base": "ACMIL (base)",
        "IBMIL-base": "IBMIL (base)",
        "Ours-GMMamba-v_temp2_cga_ls_cls": "Ours-GMMamba (v_temp2_cga_ls_cls)",
    }
    
    rows = []
    
    grouped_entries = {}
    for entry in manifest["entries"]:
        if entry.get("dataset") != "TCGA-ESCA" or entry.get("protocol_id") != "direct-root-esca156":
            continue
        m_v = f"{entry.get('method', '')}-{entry.get('variant', '')}"
        method_table = method_map.get(m_v, m_v)
        if method_table not in grouped_entries:
            grouped_entries[method_table] = []
        grouped_entries[method_table].append(entry)

    columns = [
        "claim_or_table_cell", "dataset", "fold", "method", "metric", "reported_value", 
        "raw_prediction_path", "metric_source_path", "config_or_command_path", "split_path", 
        "split_sha256", "prediction_sha256", "code_commit", "protocol_label", "status", "discrepancy_note"
    ]
    
    for method, metrics in pooled_values.items():
        entries = grouped_entries.get(method, [])
        for metric, val in metrics.items():
            raw_preds = []
            configs = []
            splits = []
            split_shas = []
            pred_shas = []
            commits = []
            for entry in entries:
                pred = entry.get("test_prediction_path", "")
                conf = entry.get("config_path", "")
                split = entry.get("split_path", "")
                
                raw_preds.append(pred if pred else "MISSING")
                configs.append(conf if conf else "MISSING")
                splits.append(split if split else "MISSING")
                
                split_shas.append(get_sha256(split))
                pred_shas.append(get_sha256(pred))
                commits.append(get_git_commit(pred))

            row = {
                "claim_or_table_cell": f"{method} - {metric} (Pooled)",
                "dataset": entries[0].get("dataset", "TCGA-ESCA") if entries else "TCGA-ESCA",
                "fold": "pooled",
                "method": method,
                "metric": metric,
                "reported_value": val,
                "raw_prediction_path": ",".join(raw_preds) if raw_preds else "MISSING",
                "metric_source_path": "reports/audits/OFFICIAL_PRE_GRACE_RESULTS.md",
                "config_or_command_path": ",".join(configs) if configs else "MISSING",
                "split_path": ",".join(splits) if splits else "MISSING",
                "split_sha256": ",".join(split_shas) if split_shas else "MISSING",
                "prediction_sha256": ",".join(pred_shas) if pred_shas else "MISSING",
                "code_commit": commits[0] if commits else "MISSING",
                "protocol_label": entries[0].get("protocol_id", "direct-root-esca156") if entries else "direct-root-esca156",
                "status": "PROVENANCE_FOUND" if (raw_preds and "MISSING" not in raw_preds) else "MISSING",
                "discrepancy_note": "None" if (raw_preds and "MISSING" not in raw_preds) else "Missing some prediction files"
            }
            rows.append(row)

        for entry in entries:
            pred = entry.get("test_prediction_path", "")
            conf = entry.get("config_path", "")
            split = entry.get("split_path", "")
            for metric in metrics.keys():
                row = {
                    "claim_or_table_cell": f"{method} - {metric} (Fold {entry.get('fold')})",
                    "dataset": entry.get("dataset"),
                    "fold": str(entry.get("fold")),
                    "method": method,
                    "metric": metric,
                    "reported_value": "NOT_IN_TABLE",
                    "raw_prediction_path": pred if pred else "MISSING",
                    "metric_source_path": "NOT_IN_TABLE",
                    "config_or_command_path": conf if conf else "MISSING",
                    "split_path": split if split else "MISSING",
                    "split_sha256": get_sha256(split),
                    "prediction_sha256": get_sha256(pred),
                    "code_commit": get_git_commit(pred),
                    "protocol_label": entry.get("protocol_id"),
                    "status": "PROVENANCE_FOUND" if pred else "MISSING",
                    "discrepancy_note": "None" if pred else "Missing prediction file"
                }
                rows.append(row)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Inventory saved to {output_path}")

if __name__ == "__main__":
    main()
