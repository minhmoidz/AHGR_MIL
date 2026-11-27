import os
import re
import pandas as pd

def parse_p4_file(file_path):
    with open(file_path, "r") as f:
        content = f.read()
        
    # Find Cohort and K
    cohort_match = re.search(r"Cohort family:\s*(\w+)", content)
    k_match = re.search(r"K=(\d+)", content)
    
    if not cohort_match or not k_match:
        return None
        
    cohort = cohort_match.group(1).lower()
    k = int(k_match.group(1))
    
    # Parse methods and metrics
    method_blocks = re.findall(r"--- ([\w\- \(\)\=\+\%\@,\/]+) ---\nRecall@1:\s*([0-9\.]+) ± ([0-9\.]+)\nRecall@5:\s*([0-9\.]+) ± ([0-9\.]+)\nRecall@10:\s*([0-9\.]+) ± ([0-9\.]+)\nmAP:\s*([0-9\.]+) ± ([0-9\.]+)", content)
    
    records = []
    for block in method_blocks:
        method_name, r1_m, r1_s, r5_m, r5_s, r10_m, r10_s, map_m, map_s = block
        records.append({
            "cohort": cohort,
            "K": k,
            "method": method_name.strip(),
            "Recall@1": f"{float(r1_m):.4f}±{float(r1_s):.4f}",
            "Recall@5": f"{float(r5_m):.4f}±{float(r5_s):.4f}",
            "Recall@10": f"{float(r10_m):.4f}±{float(r10_s):.4f}",
            "mAP": f"{float(map_m):.4f}±{float(map_s):.4f}",
            "mAP_val": float(map_m)
        })
        
    return records

def main():
    log_dir = "/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/docs/logs"
    all_records = []
    
    for filename in os.listdir(log_dir):
        if filename.startswith("P4_kill_switch_") and filename.endswith(".txt") and not filename == "P4_kill_switch_kidney.txt":
            file_path = os.path.join(log_dir, filename)
            records = parse_p4_file(file_path)
            if records:
                all_records.extend(records)
                
    df = pd.DataFrame(all_records)
    if df.empty:
        print("No records parsed.")
        return
        
    # Save parsed records to CSV
    csv_out = os.path.join(log_dir, "P4_aggregated_results.csv")
    df.to_csv(csv_out, index=False)
    print(f"Aggregated results saved to {csv_out}")
    
    # Print formatted Markdown Tables for Kidney and Lung
    for cohort in ["kidney", "lung"]:
        print(f"\n### {cohort.upper()} COHORT RETRIEVAL BENCHMARK SUMMARY")
        cohort_df = df[df["cohort"] == cohort]
        
        # We want to pivot the table to show methods vs K values
        # Let's show table per K value
        for k in sorted(cohort_df["K"].unique()):
            print(f"\n#### K = {k} Prototypes")
            k_df = cohort_df[cohort_df["K"] == k].copy()
            # Sort by mAP descending
            k_df = k_df.sort_values(by="mAP_val", ascending=False)
            
            print("| Method | Recall@1 | Recall@5 | Recall@10 | mAP |")
            print("| :--- | :---: | :---: | :---: | :---: |")
            for _, row in k_df.iterrows():
                print(f"| {row['method']} | {row['Recall@1']} | {row['Recall@5']} | {row['Recall@10']} | {row['mAP']} |")

if __name__ == "__main__":
    main()
