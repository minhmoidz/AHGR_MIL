#!/usr/bin/env python3
import sys
from pathlib import Path

ROOT = Path("/home/minhtt/Gmmamba_ours")
if str(ROOT / "reports/analyses") not in sys.path:
    sys.path.insert(0, str(ROOT / "reports/analyses"))

import pandas as pd
from checkpoint_prediction_export import load_manifest, select_entries, _execute_adapter

def main():
    report_path = ROOT / "reports/analyses/candidate_a/validation_recovery_feasibility.tsv"
    df = pd.read_csv(report_path, sep="\t")
    
    target_methods = {"ACMIL", "DSMIL", "IBMIL", "TransMIL"}
    ready = df[(df["recovery_status"] == "replay_required") & (df["method"].isin(target_methods))]
    
    manifest = load_manifest()
    
    print(f"Starting batch export for {len(ready)} artifacts...")
    success = 0
    failed = 0
    
    for idx, row in ready.iterrows():
        art_id = row["artifact_id"]
        entries = select_entries(manifest, [art_id])
        if not entries:
            print(f"[{art_id}] ERROR: manifest entry not found")
            failed += 1
            continue
        entry = entries[0]
        try:
            res = _execute_adapter(entry, overwrite=True)
            rep = res["replay_result"]
            print(f"[{art_id}] OK status={rep['status']} max_diff={rep['max_probability_abs_diff']:.2e}")
            success += 1
        except Exception as e:
            print(f"[{art_id}] FAIL: {e}")
            failed += 1

    print(f"Batch export completed: success={success}, failed={failed}")

if __name__ == "__main__":
    main()
