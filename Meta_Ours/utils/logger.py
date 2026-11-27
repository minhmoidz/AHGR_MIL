import os
import csv
import json
import numpy as np
from datetime import datetime

class GlobalLogger:
    def __init__(self, report_path, args=None):
        self.report_path = report_path
        self.args = args
        self.last_val_auc_map = {} # Map Fold_ID -> last_val_auc
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.report_path), exist_ok=True)
        
        # Header for the unified table
        self.headers = [
            'Fold_ID', 'Epoch', 'LR', 
            'Train_Loss', 'Val_Loss', 
            'Train_AUC', 'Val_AUC', 'Test_AUC', 
            'Val_F1', 'Val_Precision', 'Val_Recall', 
            'Is_Unstable'
        ]
        
        # Initialize file if not exists
        if not os.path.exists(self.report_path):
            with open(self.report_path, mode='w', newline='') as f:
                writer = csv.writer(f)
                # 1. Metadata Header
                writer.writerow(["# GMMamba TCGA-ESCA Unified Report"])
                writer.writerow(["# Generated At", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
                writer.writerow(["# Dataset Summary", "Total Slides: 156, Class Ratio: 90/66 (Squamous/Adeno)"])
                writer.writerow(["# Encoder", "ResNet18-ImageNet (512D)"])
                if args:
                    writer.writerow(["# Hyperparameters", f"LR: {args.lr}, WD: 1e-5, BS: 1, Dropout: {args.drop_out}"])
                writer.writerow([])
                writer.writerow(self.headers)

    def log_epoch(self, fold_id, epoch, lr, metrics):
        """
        metrics: dict containing keys like 'train_loss', 'val_loss', 'train_auc', etc.
        """
        val_auc = metrics.get('val_auc', 0)
        is_unstable = False
        
        last_val_auc = self.last_val_auc_map.get(fold_id, -1)
        if last_val_auc > 0:
            drop = (last_val_auc - val_auc) / last_val_auc
            if drop > 0.15:
                is_unstable = True
        self.last_val_auc_map[fold_id] = val_auc
        
        row = [
            fold_id, epoch, lr if isinstance(lr, str) else f"{lr:.8f}",
            f"{metrics.get('train_loss', 0):.4f}", f"{metrics.get('val_loss', 0):.4f}",
            f"{metrics.get('train_auc', 0):.4f}", f"{metrics.get('val_auc', 0):.4f}", f"{metrics.get('test_auc', 0):.4f}",
            f"{metrics.get('val_f1', 0):.4f}", f"{metrics.get('val_precision', 0):.4f}", f"{metrics.get('val_recall', 0):.4f}",
            is_unstable
        ]
        
        with open(self.report_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)

    @staticmethod
    def finalize_report(report_path, fold_performance_list, misclass_map):
        """
        Appends the summary section.
        fold_performance_list: list of dicts {fold_id, best_epoch, val_auc, test_auc, test_f1}
        misclass_map: dict {slide_id: count_misclassified}
        """
        with open(report_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([])
            writer.writerow(["# FINAL SUMMARY SECTION"])
            
            # Best performes for each fold
            writer.writerow(["Fold", "Best_Epoch", "Val_AUC", "Test_AUC", "Test_F1"])
            aucs, f1s = [], []
            for p in fold_performance_list:
                writer.writerow([p['fold'], p['best_epoch'], f"{p['val_auc']:.4f}", f"{p['test_auc']:.4f}", f"{p['test_f1']:.4f}"])
                aucs.append(p['test_auc'])
                f1s.append(p['test_f1'])
            
            # Mean / Std
            writer.writerow([])
            writer.writerow(["Metric", "Mean", "Std"])
            writer.writerow(["Test_AUC", f"{np.mean(aucs):.4f}", f"{np.std(aucs):.4f}"])
            writer.writerow(["Test_F1", f"{np.mean(f1s):.4f}", f"{np.std(f1s):.4f}"])
            
            # Failure Analysis
            writer.writerow([])
            writer.writerow(["# FAILURE ANALYSIS (Consistently Misclassified)"])
            writer.writerow(["Slide_ID", "Misclassified_Count"])
            # Filter for slides misclassified in more than 2 folds (or at least consistently)
            sorted_misclass = sorted(misclass_map.items(), key=lambda x: x[1], reverse=True)
            for slide_id, count in sorted_misclass:
                if count >= 3: # Highly frequent
                    writer.writerow([slide_id, count])
