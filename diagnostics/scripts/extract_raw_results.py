import os
import json
import pandas as pd
import glob
import yaml
import re

def parse_metrics(metrics_file):
    with open(metrics_file, 'r') as f:
        try:
            return json.load(f)
        except:
            return {}

def extract():
    results_dir = "results"
    records = []
    
    for root, dirs, files in os.walk(results_dir):
        if 'config.yaml' in files or 'args.json' in files:
            # this is a leaf directory
            config_path = os.path.join(root, 'config.yaml')
            if not os.path.exists(config_path):
                config_path = os.path.join(root, 'args.json')
                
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
            seed = config.get('seed', 'UNK')
            fold = config.get('fold', 'UNK')
            encoder = config.get('encoder', 'UNK')
            if encoder == 'UNK':
                fdir = config.get('feature_dir', '')
                if 'pl_resnet' in fdir.lower(): encoder = 'ResNet50'
                elif 'conch' in fdir.lower(): encoder = 'CONCH'
                elif 'uni' in fdir.lower(): encoder = 'UNI'
                elif 'ctranspath' in fdir.lower(): encoder = 'CTransPath'
                else: encoder = 'UNK'
                
            # try to find metrics file
            # it might be in metrics.json or we have to parse from csv
            metrics = {}
            metrics_json = os.path.join(root, 'metrics.json')
            if os.path.exists(metrics_json):
                metrics = parse_metrics(metrics_json)
            
            auroc = metrics.get('test_auc', metrics.get('val_auc', ''))
            acc = metrics.get('test_acc', metrics.get('val_acc', ''))
            macro_f1 = metrics.get('test_f1', metrics.get('val_f1', ''))
            
            # extract from csv if not in json
            if auroc == '':
                csv_files = glob.glob(os.path.join(root, 'metrics_*.csv'))
                if csv_files:
                    try:
                        df = pd.read_csv(csv_files[0])
                        if len(df) > 0:
                            last_row = df.iloc[-1]
                            auroc = last_row.get('auc', '')
                            acc = last_row.get('acc', '')
                            macro_f1 = last_row.get('f1', '')
                    except: pass
                    
            best_epoch = ''
            total_epochs = config.get('epoch', 100)
            
            # Check train log for actual epochs
            train_log = os.path.join(root, 'train_log.txt')
            if not os.path.exists(train_log):
                train_log = os.path.join(root, 'train.log')
                
            if os.path.exists(train_log):
                with open(train_log, 'r') as f:
                    lines = f.readlines()
                    # find last epoch printed
                    for line in reversed(lines):
                        m = re.search(r'Epoch \[(\d+)\]', line)
                        if m:
                            best_epoch = m.group(1)
                            break
                            
            records.append({
                "dataset": dataset,
                "experiment_group": os.path.basename(os.path.dirname(root)),
                "mode": os.path.basename(root).split('_')[0] if mode=='UNK' else mode,
                "seed": seed,
                "fold": fold,
                "encoder": encoder,
                "auroc": auroc,
                "auprc": metrics.get('auprc', ''),
                "acc": acc,
                "macro_f1": macro_f1,
                "balanced_acc": metrics.get('balanced_acc', ''),
                "ece": metrics.get('ece', ''),
                "brier": metrics.get('brier', ''),
                "nll": metrics.get('nll', ''),
                "n_val_slides": '', # not easily extractable without reading datasets
                "best_epoch": best_epoch,
                "total_epochs": total_epochs,
                "ckpt_path": os.path.join(root, 'best_model.pth') if os.path.exists(os.path.join(root, 'best_model.pth')) else '',
                "args_json_path": config_path
            })
            
    df = pd.DataFrame(records)
    os.makedirs("diagnostics/data", exist_ok=True)
    df.to_csv("diagnostics/data/all_results_raw.csv", index=False)
    print(f"Extracted {len(records)} results")

if __name__ == '__main__':
    extract()
