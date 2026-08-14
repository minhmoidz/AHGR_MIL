import os
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from huggingface_hub import HfApi

def main():
    DEST_DIR = "/home/minhtt/Gmmamba_ours/data/TCGA-RCC_Sample/all_features"
    CSV_PATH = "/home/minhtt/Gmmamba_ours/dataset_csv/TCGA-RCC_Sample.csv"
    SPLITS_DIR = "/home/minhtt/Gmmamba_ours/splits/TCGA-RCC_Sample"
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    os.makedirs(SPLITS_DIR, exist_ok=True)
    
    api = HfApi()
    repo_id = "W8Yi/tcga-wsi-uni2h-features"
    files = api.list_repo_files(repo_id, repo_type="dataset")
    
    # Map filename to class label
    file_to_label = {}
    label_map = {"TCGA-KICH": 0, "TCGA-KIRC": 1, "TCGA-KIRP": 2}
    
    for f in files:
        if f.endswith(".h5"):
            basename = os.path.basename(f)
            slide_id = basename.replace(".h5", "")
            if "KICH" in f:
                file_to_label[slide_id] = 0
            elif "KIRC" in f:
                file_to_label[slide_id] = 1
            elif "KIRP" in f:
                file_to_label[slide_id] = 2
                
    # Now look at what we actually downloaded
    downloaded_files = [f for f in os.listdir(DEST_DIR) if f.endswith(".h5")]
    data = []
    for f in downloaded_files:
        slide_id = f.replace(".h5", "")
        if slide_id in file_to_label:
            data.append({"slide_id": slide_id, "label": file_to_label[slide_id]})
            
    df = pd.DataFrame(data)
    df.to_csv(CSV_PATH, index=False)
    print(f"Generated {CSV_PATH} with {len(df)} samples.")
    
    # Generate 5-fold splits
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df['label'])):
        fold_df = df.copy()
        fold_df['split'] = 'train'
        fold_df.iloc[val_idx, fold_df.columns.get_loc('split')] = 'val'
        
        # We will split the val_idx in half to get a test set
        mid = len(val_idx) // 2
        test_idx = val_idx[:mid]
        val_idx = val_idx[mid:]
        
        fold_df.iloc[val_idx, fold_df.columns.get_loc('split')] = 'val'
        fold_df.iloc[test_idx, fold_df.columns.get_loc('split')] = 'test'
        
        fold_df.to_csv(os.path.join(SPLITS_DIR, f"fold_{fold}.csv"), index=False)
        print(f"Saved fold {fold} with {len(train_idx)} train samples, {len(val_idx)} val samples, {len(test_idx)} test samples.")
        
if __name__ == "__main__":
    main()
