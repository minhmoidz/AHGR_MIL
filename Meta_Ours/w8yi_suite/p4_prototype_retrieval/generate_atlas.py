import os
import sys
import argparse
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def parse_args():
    parser = argparse.ArgumentParser(description="W8Yi Suite Paper 4: Morphology Atlas Generator")
    parser.add_argument("--k", type=int, default=20, choices=[5, 10, 20, 50],
                        help="Number of prototypes per slide to visualize (default: 20)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for dimensional reduction")
    parser.add_argument("--data_cache", type=str, default="/home/minhtt/Gmmamba_ours/data_cache",
                        help="Path to slide representations cache directory")
    parser.add_argument("--split_dir", type=str, default="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits",
                        help="Path to splits folder")
    parser.add_argument("--output_dir", type=str, default="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/docs/logs",
                        help="Path to save figures and reports")
    parser.add_argument("--max_slides", type=int, default=None,
                        help="Max slides per cohort to load (for faster testing, default: None)")
    return parser.parse_args()

def main():
    args = parse_args()
    np.random.seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    
    cohorts = ["TCGA-KICH", "TCGA-KIRC", "TCGA-KIRP", "TCGA-LUAD", "TCGA-LUSC"]
    cohort_colors = {
        "TCGA-KICH": "#2ca02c",  # Green
        "TCGA-KIRC": "#d62728",  # Red
        "TCGA-KIRP": "#9467bd",  # Purple
        "TCGA-LUAD": "#ff7f0e",  # Orange
        "TCGA-LUSC": "#1f77b4"   # Blue
    }
    
    print(f"=== Generating Morphology Atlas (K={args.k}, seed={args.seed}) ===")
    
    # 1. Gather all slide IDs and labels from fold 0 splits
    all_slides = []
    for cohort in cohorts:
        split_file = os.path.join(args.split_dir, cohort, "fold_0.csv")
        if not os.path.exists(split_file):
            print(f"Error: Split file not found at {split_file}.")
            sys.exit(1)
            
        df = pd.read_csv(split_file)
        
        # Keep track of count
        count = 0
        for idx, row in df.iterrows():
            if args.max_slides is not None and count >= args.max_slides:
                break
                
            slide_id = row["slide_id"]
            
            # Check for cache file (prefer v3 which contains spatial compactness, then v2, then v1)
            cache_path_v3 = os.path.join(args.data_cache, f"{slide_id}_k{args.k}_s42_v3.npz")
            cache_path_v2 = os.path.join(args.data_cache, f"{slide_id}_k{args.k}_s42_v2.npz")
            cache_path_v1 = os.path.join(args.data_cache, f"{slide_id}_k{args.k}_s42.npz")
            
            h5_path = None
            if os.path.exists(cache_path_v3):
                h5_path = cache_path_v3
            elif os.path.exists(cache_path_v2):
                h5_path = cache_path_v2
            elif os.path.exists(cache_path_v1):
                h5_path = cache_path_v1
                
            if h5_path is not None:
                all_slides.append({
                    "slide_id": slide_id,
                    "patient_id": row["patient_id"],
                    "cohort": cohort,
                    "cache_path": h5_path,
                    "split": row["split"]
                })
                count += 1
                
    slides_df = pd.DataFrame(all_slides)
    print(f"Total slides with cached representations: {len(slides_df)}")
    if len(slides_df) == 0:
        print("Error: No cached files found. Run retrieval_bench.py first.")
        sys.exit(1)
        
    print(slides_df["cohort"].value_counts().to_string())
    
    # 2. Load prototypes
    print("\nLoading prototypes from cache...")
    all_protos = []
    proto_metadata = []
    
    for idx, row in slides_df.iterrows():
        try:
            data = np.load(row["cache_path"])
            protos = data["prototypes"]  # Shape: [K, 1536]
            
            # Ensure it is normalized
            norms = np.linalg.norm(protos, axis=1, keepdims=True) + 1e-8
            protos = protos / norms
            
            for p_idx in range(len(protos)):
                all_protos.append(protos[p_idx])
                proto_metadata.append({
                    "slide_id": row["slide_id"],
                    "patient_id": row["patient_id"],
                    "cohort": row["cohort"],
                    "split": row["split"],
                    "proto_idx": p_idx
                })
        except Exception as e:
            print(f"Error loading {row['slide_id']}: {e}")
            
    all_protos = np.array(all_protos)
    meta_df = pd.DataFrame(proto_metadata)
    print(f"Total loaded prototype vectors: {len(all_protos)} (dimension: {all_protos.shape[1]})")
    
    # 3. Dimensionality Reduction (PCA + t-SNE)
    print("\nReducing dimensions using PCA (1536 -> 50)...")
    pca = PCA(n_components=50, random_state=args.seed)
    protos_pca = pca.fit_transform(all_protos)
    print(f"PCA complete. Cumulative explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    
    print("\nRunning t-SNE (50 -> 2)...")
    # Setting n_jobs=-1 to use multi-threading
    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=args.seed, n_jobs=-1, verbose=1)
    coords_2d = tsne.fit_transform(protos_pca)
    print("t-SNE complete.")
    
    meta_df["tsne_x"] = coords_2d[:, 0]
    meta_df["tsne_y"] = coords_2d[:, 1]
    
    # Save coordinates
    csv_out = os.path.join(args.output_dir, f"P4_atlas_coordinates_K{args.k}.csv")
    meta_df.to_csv(csv_out, index=False)
    print(f"Coordinates saved to: {csv_out}")
    
    # 4. Plotting
    sns.set_theme(style="whitegrid")
    
    # --- Plot 1: Pan-Cancer Atlas ---
    print("\nGenerating Pan-Cancer Morphology Atlas plot...")
    plt.figure(figsize=(12, 10))
    
    for cohort in cohorts:
        subset = meta_df[meta_df["cohort"] == cohort]
        plt.scatter(
            subset["tsne_x"], subset["tsne_y"],
            c=cohort_colors[cohort],
            label=cohort,
            alpha=0.4,
            s=8,
            edgecolors='none'
        )
        
    plt.title(f"Pan-Cancer WSI Morphology Atlas (K={args.k} prototypes/slide)\nFeature Space: UNI2-h (1536-D) | Projection: t-SNE", fontsize=14, fontweight='bold')
    plt.xlabel("t-SNE Dimension 1", fontsize=12)
    plt.ylabel("t-SNE Dimension 2", fontsize=12)
    
    # Customize legend
    lgnd = plt.legend(title="Cohorts", loc="upper right", frameon=True, fontsize=10)
    for handle in lgnd.legend_handles:
        handle.set_sizes([30])
        handle.set_alpha(1.0)
        
    plt.tight_layout()
    plot_out = os.path.join(args.output_dir, f"P4_pan_cancer_morphology_atlas_K{args.k}.png")
    plt.savefig(plot_out, dpi=300)
    plt.close()
    print(f"Pan-cancer plot saved to: {plot_out}")
    
    # --- Plot 2: Kidney Triad Atlas ---
    print("Generating Kidney Triad Morphology Atlas plot...")
    plt.figure(figsize=(10, 8))
    kidney_cohorts = ["TCGA-KICH", "TCGA-KIRC", "TCGA-KIRP"]
    for cohort in kidney_cohorts:
        subset = meta_df[meta_df["cohort"] == cohort]
        plt.scatter(
            subset["tsne_x"], subset["tsne_y"],
            c=cohort_colors[cohort],
            label=cohort,
            alpha=0.5,
            s=12,
            edgecolors='none'
        )
    plt.title(f"Kidney Cohorts Morphology Atlas (K={args.k} prototypes/slide)", fontsize=13, fontweight='bold')
    plt.xlabel("t-SNE Dimension 1", fontsize=11)
    plt.ylabel("t-SNE Dimension 2", fontsize=11)
    lgnd = plt.legend(title="Kidney Cohorts", loc="upper right", frameon=True)
    for handle in lgnd.legend_handles:
        handle.set_sizes([40])
        handle.set_alpha(1.0)
    plt.tight_layout()
    kidney_out = os.path.join(args.output_dir, f"P4_kidney_morphology_atlas_K{args.k}.png")
    plt.savefig(kidney_out, dpi=300)
    plt.close()
    print(f"Kidney plot saved to: {kidney_out}")
    
    # --- Plot 3: Lung Doublet Atlas ---
    print("Generating Lung Doublet Morphology Atlas plot...")
    plt.figure(figsize=(10, 8))
    lung_cohorts = ["TCGA-LUAD", "TCGA-LUSC"]
    for cohort in lung_cohorts:
        subset = meta_df[meta_df["cohort"] == cohort]
        plt.scatter(
            subset["tsne_x"], subset["tsne_y"],
            c=cohort_colors[cohort],
            label=cohort,
            alpha=0.5,
            s=12,
            edgecolors='none'
        )
    plt.title(f"Lung Cohorts Morphology Atlas (K={args.k} prototypes/slide)", fontsize=13, fontweight='bold')
    plt.xlabel("t-SNE Dimension 1", fontsize=11)
    plt.ylabel("t-SNE Dimension 2", fontsize=11)
    lgnd = plt.legend(title="Lung Cohorts", loc="upper right", frameon=True)
    for handle in lgnd.legend_handles:
        handle.set_sizes([40])
        handle.set_alpha(1.0)
    plt.tight_layout()
    lung_out = os.path.join(args.output_dir, f"P4_lung_morphology_atlas_K{args.k}.png")
    plt.savefig(lung_out, dpi=300)
    plt.close()
    print(f"Lung plot saved to: {lung_out}")
    
    # 5. Write stats report
    report_path = os.path.join(args.output_dir, f"P4_atlas_stats_K{args.k}.txt")
    with open(report_path, "w") as f:
        f.write("=== W8Yi Suite Paper 4: Morphology Atlas Stats ===\n")
        f.write(f"Prototypes per slide (K): {args.k}\n")
        f.write(f"Total slides loaded: {len(slides_df)}\n")
        f.write(f"Total prototype vectors: {len(all_protos)}\n")
        f.write(f"PCA explained variance ratio (50 components): {pca.explained_variance_ratio_.sum():.4f}\n")
        f.write("\nBreakdown by Cohort:\n")
        f.write(meta_df["cohort"].value_counts().to_string())
        f.write("\n")
    print(f"Stats report saved to: {report_path}")
    print("\n=== Atlas Generation Complete! ===")

if __name__ == "__main__":
    main()
