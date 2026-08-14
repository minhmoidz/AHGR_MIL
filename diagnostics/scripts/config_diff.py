import os
import json
import yaml
import pandas as pd

def extract_configs():
    results_dir = "results"
    records = []
    keys_to_extract = ['gamma_group', 'group_aux_gamma', 'gamma_patch', 'patch_aux_gamma', 
                       'alpha', 'group_alpha', 'patch_alpha', 'beta', 'group_beta', 'patch_beta', 
                       'w_min', 'group_w_min', 'patch_w_min', 'w_max', 'group_w_max', 'patch_w_max',
                       'temperature', 'group_tau', 'patch_tau', 'lr', 'weight_decay', 
                       'label_smoothing', 'epoch', 'epochs', 'scheduler', 'use_swa', 
                       'split_csv', 'seed', 'feature_dir', 'dataset', 'method', 'fold']
    
    for root, dirs, files in os.walk(results_dir):
        config_path = None
        if 'config.yaml' in files:
            config_path = os.path.join(root, 'config.yaml')
        elif 'args.json' in files:
            config_path = os.path.join(root, 'args.json')
            
        if config_path:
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
                
            record = {'experiment_path': root}
            for k, v in config.items():
                record[k] = v
            records.append(record)
            
    df = pd.DataFrame(records)
    # Ensure some columns exist
    df.to_csv("diagnostics/data/config_matrix.csv", index=False)
    
    # Filter specific experiments for P1 vs P6 comparison
    # p1_lung: results/p1_baselines/TCGA-Lung/hier_fold*
    # p6_lung: results/p6_lung/TCGA-Lung/hier_p3_seed42_fold*
    print(f"Extracted configs from {len(records)} experiments to config_matrix.csv")

if __name__ == '__main__':
    extract_configs()
