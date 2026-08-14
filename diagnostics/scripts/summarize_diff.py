import pandas as pd

def main():
    df = pd.read_csv("diagnostics/data/config_matrix.csv")
    
    # define groups
    def get_group(path):
        if "results/p1_baselines" in path and "hier" in path: return "P1_HIER"
        if "results/p6_lung" in path and "hier" in path: return "P6_HIER"
        if "results/p5_esca" in path and "hier" in path: return "P5_HIER"
        if "results/p6_rcc" in path and "hier" in path: return "P6_HIER_RCC"
        if "results/p5_esca" in path and "ier" in path and "hier" not in path: return "P5_IER"
        return "OTHER"
        
    df['group'] = df['experiment_path'].apply(get_group)
    
    p1 = df[df['group'] == 'P1_HIER']
    p6 = df[df['group'] == 'P6_HIER']
    
    important_cols = ['group_aux_gamma', 'patch_aux_gamma', 'group_alpha', 'group_beta', 'patch_alpha', 'patch_beta', 'lr', 'weight_decay', 'label_smoothing', 'epoch', 'use_swa']
    
    lines = ["# Hyperparameter Differences", ""]
    
    for col in important_cols:
        if col in df.columns:
            p1_vals = set(p1[col].dropna().unique())
            p6_vals = set(p6[col].dropna().unique())
            if p1_vals != p6_vals:
                lines.append(f"**{col}**:")
                lines.append(f"- P1 HIER: {list(p1_vals)}")
                lines.append(f"- P6 HIER: {list(p6_vals)}")
                lines.append("")
                
    with open("diagnostics/config_diff_summary.md", "w") as f:
        f.write("\n".join(lines))
        f.write("\n**Trả lời:** P1 HIER và P6 HIER khác nhau ở những tham số: ")
        f.write(", ".join([c for c in important_cols if c in df.columns and set(p1[c].dropna().unique()) != set(p6[c].dropna().unique())]))
        
if __name__ == '__main__':
    main()
