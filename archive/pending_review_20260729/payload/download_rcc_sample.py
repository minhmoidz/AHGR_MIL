import os
import shutil
from huggingface_hub import HfApi, hf_hub_download

# Configuration
REPO_ID = "W8Yi/tcga-wsi-uni2h-features"
NUM_SAMPLES_PER_CLASS = 20
DEST_DIR = "/home/minhtt/Gmmamba_ours/data/TCGA-RCC_Sample/all_features"

def main():
    os.makedirs(DEST_DIR, exist_ok=True)
    api = HfApi()
    
    print(f"Fetching file list from {REPO_ID}...")
    files = api.list_repo_files(REPO_ID, repo_type="dataset")
    
    kich_files = [f for f in files if "KICH" in f and f.endswith(".h5")]
    kirc_files = [f for f in files if "KIRC" in f and f.endswith(".h5")]
    kirp_files = [f for f in files if "KIRP" in f and f.endswith(".h5")]
    
    print(f"Found {len(kich_files)} KICH, {len(kirc_files)} KIRC, {len(kirp_files)} KIRP files.")
    
    target_files = kich_files[:NUM_SAMPLES_PER_CLASS] + kirc_files[:NUM_SAMPLES_PER_CLASS] + kirp_files[:NUM_SAMPLES_PER_CLASS]
    
    print(f"Downloading {len(target_files)} files to {DEST_DIR}...")
    for idx, filepath in enumerate(target_files):
        print(f"Downloading [{idx+1}/{len(target_files)}]: {filepath}")
        try:
            local_path = hf_hub_download(repo_id=REPO_ID, filename=filepath, repo_type="dataset")
            dest_filepath = os.path.join(DEST_DIR, os.path.basename(filepath))
            shutil.copy2(local_path, dest_filepath)
        except Exception as e:
            print(f"Error downloading {filepath}: {e}")
            
    print("Download and copy complete!")

if __name__ == "__main__":
    main()
