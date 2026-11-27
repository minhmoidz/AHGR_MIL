import os
import json
import pandas as pd
from huggingface_hub import HfApi

def crawl_w8yi_repo(repo_id="W8Yi/tcga-wsi-uni2h-features", output_dir="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/docs/logs"):
    print(f"Connecting to Hugging Face Hub to crawl '{repo_id}' tree recursively...")
    api = HfApi()
    
    # Retrieve repository tree recursively
    try:
        files = api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=True)
    except Exception as e:
        print(f"Error querying Hugging Face Hub: {e}")
        return
        
    records = []
    
    for f in files:
        path = getattr(f, "path", getattr(f, "rpath", None))
        if path is None:
            continue
            
        parts = path.split('/')
        # File path pattern: {cohort}/features/{slide_id}.h5
        if len(parts) == 3 and parts[1] == "features" and parts[2].endswith(".h5"):
            cohort = parts[0]
            filename = parts[2]
            slide_id = filename.replace(".h5", "")
            
            # Parse TCGA barcode
            # Example: TCGA-OR-A5J1-01Z-00-DX1
            barcode = slide_id
            case_id = barcode[:12] if len(barcode) >= 12 else "unknown"
            tss = barcode[5:7] if len(barcode) >= 7 else "unknown"
            sample_type = barcode[13:15] if len(barcode) >= 15 else "unknown"
            
            size_bytes = getattr(f, "size", 0) or 0
            
            records.append({
                "cohort": cohort,
                "slide_id": slide_id,
                "case_id": case_id,
                "tss": tss,
                "sample_type": sample_type,
                "file_size_bytes": size_bytes
            })
            
    if not records:
        print("No WSI feature H5 files found in the repository tree.")
        return
        
    df = pd.DataFrame(records)
    
    # Ensure output logs directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Save raw manifest
    manifest_csv = os.path.join(output_dir, "w8yi_raw_manifest.csv")
    df.to_csv(manifest_csv, index=False)
    print(f"Saved raw manifest with {len(df)} slides to {manifest_csv}")
    
    # Calculate statistics
    summary = {
        "total_slides": len(df),
        "total_unique_patients": df["case_id"].nunique(),
        "total_size_gb": float(df["file_size_bytes"].sum() / 1e9),
        "cohorts": {}
    }
    
    cohorts_list = df["cohort"].unique()
    for cohort in sorted(cohorts_list):
        cdf = df[df["cohort"] == cohort]
        
        # TSS distribution
        tss_counts = cdf["tss"].value_counts().to_dict()
        # Sample type distribution
        sample_counts = cdf["sample_type"].value_counts().to_dict()
        
        summary["cohorts"][cohort] = {
            "slide_count": len(cdf),
            "unique_patients": cdf["case_id"].nunique(),
            "total_size_gb": float(cdf["file_size_bytes"].sum() / 1e9),
            "tss_distribution": tss_counts,
            "sample_type_distribution": sample_counts
        }
        
    # Save summary JSON
    summary_json = os.path.join(output_dir, "w8yi_summary.json")
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"Saved manifest summary statistics to {summary_json}")
    
    # Print high-level overview
    print("\n" + "="*72)
    print("W8Yi DATASET CRAWL SUMMARY OVERVIEW")
    print("="*72)
    print(f"Total Cohorts         : {len(summary['cohorts'])}")
    print(f"Total WSI Slides      : {summary['total_slides']}")
    print(f"Total Unique Patients : {summary['total_unique_patients']}")
    print(f"Total Storage Size    : {summary['total_size_gb']:.2f} GB")
    print("="*72)
    
if __name__ == "__main__":
    crawl_w8yi_repo()
