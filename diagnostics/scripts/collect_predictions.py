import os
import json
import pandas as pd
import yaml
import shutil

def extract():
    results_dir = "results"
    out_preds_dir = "diagnostics/data/predictions"
    os.makedirs(out_preds_dir, exist_ok=True)
    
    count = 0
    for root, dirs, files in os.walk(results_dir):
        if 'config.yaml' in files or 'args.json' in files or 'config.json' in files:
            config_path = os.path.join(root, 'config.yaml')
            if not os.path.exists(config_path):
                config_path = os.path.join(root, 'args.json')
            if not os.path.exists(config_path):
                config_path = os.path.join(root, 'config.json')
                
            config = {}
            if config_path.endswith('.yaml'):
                try:
                    with open(config_path, 'r') as f:
                        config = yaml.safe_load(f)
                except: pass
            else:
                try:
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                except: pass
                
            dataset = config.get('dataset', 'UNK')
            mode = config.get('method', 'UNK')
            if mode == 'UNK': 
                mode = os.path.basename(root).split('_')[0]
                
            # FIX: detect uniform control
            if config.get('grace_control') == 'uniform' or 'uniform' in root.lower():
                mode = 'uniform-ctrl'
            elif config.get('label_smoothing') == 0.05 and 'LS' in root.upper():
                mode = 'LS'
                
            seed = config.get('seed', 'UNK')
            fold = config.get('fold', 'UNK')
            
            # Check for predictions.csv
            pred_file = os.path.join(root, 'predictions.csv')
            if os.path.exists(pred_file):
                try:
                    df = pd.read_csv(pred_file)
                    df['patient_id'] = df['slide_id'].apply(lambda x: '-'.join(str(x).split('-')[:3]))
                    df.rename(columns={'label': 'y_true', 'prob_1': 'prob_class1'}, inplace=True, errors='ignore')
                    # save
                    out_name = f"{dataset}_{mode}_{seed}_fold{fold}.csv"
                    df.to_csv(os.path.join(out_preds_dir, out_name), index=False)
                    count += 1
                except Exception as e:
                    print(f"Failed to process {pred_file}: {e}")
                    
    print(f"Collected {count} predictions.")

if __name__ == '__main__':
    extract()
