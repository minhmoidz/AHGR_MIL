import os
import pandas as pd

def check_leakage():
    splits_dir = "Meta_Ours/w8yi_suite/common/splits"
            
    if not os.path.exists(splits_dir):
        print(f"Could not find splits dir")
        return
        
    results = []
    tss_results = []
    
    for dataset in os.listdir(splits_dir):
        ds_path = os.path.join(splits_dir, dataset)
        if not os.path.isdir(ds_path):
            continue
            
        for fold_file in os.listdir(ds_path):
            if not fold_file.endswith(".csv"):
                continue
                
            fold = fold_file.replace(".csv", "").replace("fold_", "")
            df = pd.read_csv(os.path.join(ds_path, fold_file))
            
            # extract TSS: TCGA-XX-... where XX is TSS
            # patient_id is e.g. TCGA-05-4244
            df['TSS'] = df['patient_id'].apply(lambda x: str(x).split('-')[1] if len(str(x).split('-')) > 1 else 'UNK')
            
            # calculate TSS distribution
            tss_dist = df.groupby(['TSS', 'label']).size().reset_index(name='count')
            for _, row in tss_dist.iterrows():
                tss_results.append({
                    "dataset": dataset,
                    "fold": fold,
                    "TSS": row['TSS'],
                    "label": row['label'],
                    "count": row['count']
                })
            
            # split analysis
            train_df = df[df['split'] == 'train']
            val_df = df[df['split'] == 'val']
            if len(val_df) == 0:
                val_df = df[df['split'] == 'test']
                
            train_slides = train_df['slide_id'].dropna().tolist()
            val_slides = val_df['slide_id'].dropna().tolist()
            
            train_patients = set(train_df['patient_id'].dropna().tolist())
            val_patients = set(val_df['patient_id'].dropna().tolist())
            
            overlap = train_patients.intersection(val_patients)
            
            # class balance
            class_counts_train = train_df['label'].value_counts().to_dict()
            class_counts_val = val_df['label'].value_counts().to_dict()
            
            results.append({
                "dataset": dataset,
                "fold": fold,
                "n_train_slides": len(train_slides),
                "n_val_slides": len(val_slides),
                "n_train_patients": len(train_patients),
                "n_val_patients": len(val_patients),
                "n_overlap_patients": len(overlap),
                "overlap_pids": list(overlap),
                "train_c0": class_counts_train.get(0, 0),
                "train_c1": class_counts_train.get(1, 0),
                "val_c0": class_counts_val.get(0, 0),
                "val_c1": class_counts_val.get(1, 0)
            })
            
    df_res = pd.DataFrame(results)
    os.makedirs("diagnostics/data", exist_ok=True)
    df_res.to_csv("diagnostics/data/split_audit.csv", index=False)
    
    df_tss = pd.DataFrame(tss_results)
    df_tss.to_csv("diagnostics/data/tss_distribution.csv", index=False)
    
    print("Done")

if __name__ == '__main__':
    check_leakage()
