import os
import sys
import argparse
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.cluster import MiniBatchKMeans
from concurrent.futures import ProcessPoolExecutor

def process_one_slide(args_tuple):
    slide_id, h5_path, k, seed = args_tuple
    cache_dir = "/home/minhtt/Gmmamba_ours/data_cache"
    cache_path = os.path.join(cache_dir, f"{slide_id}_k{k}_s{seed}_v3.npz")
    
    if os.path.exists(cache_path):
        try:
            data = np.load(cache_path)
            mean_vec = data["mean_vec"]
            prototypes = data["prototypes"]
            proto_weights = data["proto_weights"]
            medoids = data["medoids"]
            random_mean = data["random_mean"]
            spatial_compactness = float(data["spatial_compactness"])
            
            # Ensure correct shapes
            if prototypes.shape[0] < k:
                pad_width = k - prototypes.shape[0]
                prototypes = np.pad(prototypes, ((0, pad_width), (0, 0)), mode='edge')
                medoids = np.pad(medoids, ((0, pad_width), (0, 0)), mode='edge')
                proto_weights = np.pad(proto_weights, (0, pad_width), mode='constant', constant_values=0.0)
                
            return (slide_id, mean_vec, prototypes, 
                    proto_weights, medoids, random_mean,
                    spatial_compactness)
        except Exception:
            pass  # Fallback to compute
            
    mean_vec, protos, weights, medoids, random_mean, compactness = compute_representations(h5_path, k, seed)
    
    try:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(cache_path, mean_vec=mean_vec, prototypes=protos, 
                 proto_weights=weights, medoids=medoids, random_mean=random_mean,
                 spatial_compactness=compactness)
    except Exception:
        pass  # Prevent crash if write fails
        
    return slide_id, mean_vec, protos, weights, medoids, random_mean, compactness


def load_slide_features_and_coords(h5_path):
    """Load UNI2-h embeddings and coordinates from H5 file dynamically."""
    with h5py.File(h5_path, "r") as hf:
        # Load features
        feat_key = "features" if "features" in hf else "feats"
        if feat_key not in hf:
            candidates = [k for k in hf.keys() if "feat" in k.lower()]
            feat_key = candidates[0] if candidates else list(hf.keys())[0]
        feats = hf[feat_key][:]
        if feats.ndim == 3:
            feats = feats[0]
            
        # Load coordinates
        coord_key = "coords" if "coords" in hf else "coordinates"
        if coord_key not in hf:
            candidates = [k for k in hf.keys() if "coord" in k.lower()]
            coord_key = candidates[0] if candidates else None
            
        if coord_key is not None:
            coords = hf[coord_key][:]
            if coords.ndim == 3:
                coords = coords[0]
        else:
            coords = np.zeros((feats.shape[0], 2))
            
        return feats, coords

def load_slide_features(h5_path, max_patches=None):
    """Load UNI2-h embeddings from H5 file dynamically, optionally limiting patch count."""
    with h5py.File(h5_path, "r") as hf:
        feat_key = "features" if "features" in hf else "feats"
        if feat_key not in hf:
            candidates = [k for k in hf.keys() if "feat" in k.lower()]
            feat_key = candidates[0] if candidates else list(hf.keys())[0]
        ds = hf[feat_key]
        if ds.ndim == 3:
            if max_patches is not None:
                feats = ds[0, :max_patches]
            else:
                feats = ds[0]
        else:
            if max_patches is not None:
                feats = ds[:max_patches]
            else:
                feats = ds[:]
        return feats

def compute_representations(slide_path, n_clusters, seed):
    """Compute mean-pool, region-prototype, weighted prototype, medoid, random-pool, and spatial compactness representations for a slide."""
    feats, coords = load_slide_features_and_coords(slide_path)
    # 1. Mean-pool
    mean_vec = feats.mean(axis=0)
    # L2 normalize mean vector
    mean_vec = mean_vec / (np.linalg.norm(mean_vec) + 1e-8)
    
    # 2. Region-prototypes and weights via MiniBatchKMeans
    n_samples = feats.shape[0]
    n_clusters_actual = min(n_clusters, n_samples)
    spatial_compactness = 0.0
    
    if n_clusters_actual > 0:
        # Use ALL features for clustering (no downsampling) to preserve information
        kmeans = MiniBatchKMeans(n_clusters=n_clusters_actual, batch_size=1024, 
                                 max_iter=100, random_state=seed, n_init=3)
        kmeans.fit(feats)
        prototypes = kmeans.cluster_centers_
        
        # Calculate cluster weights (proportions)
        labels = kmeans.labels_
        counts = np.bincount(labels, minlength=n_clusters_actual)
        weights = counts / (counts.sum() + 1e-8)
        
        # Calculate spatial compactness: average distance of cluster patches to their spatial centroid
        compactness_list = []
        for i in range(n_clusters_actual):
            cluster_idx = np.where(labels == i)[0]
            if len(cluster_idx) > 0:
                c_coords = coords[cluster_idx]
                centroid = c_coords.mean(axis=0)
                avg_dist = np.mean(np.sqrt(np.sum((c_coords - centroid)**2, axis=1)))
                compactness_list.append(avg_dist)
        spatial_compactness = np.mean(compactness_list) if compactness_list else 0.0
        
        # Find medoids: actual slide patch closest to each cluster center
        medoids = []
        for proto in prototypes:
            # Cosine similarity between this proto and all feats
            sims = np.dot(feats, proto)
            closest_idx = np.argmax(sims)
            medoids.append(feats[closest_idx])
        medoids = np.array(medoids)
        
        # Padding if n_clusters_actual < n_clusters
        if n_clusters_actual < n_clusters:
            pad_width = n_clusters - n_clusters_actual
            prototypes = np.pad(prototypes, ((0, pad_width), (0, 0)), mode='edge')
            medoids = np.pad(medoids, ((0, pad_width), (0, 0)), mode='edge')
            weights = np.pad(weights, (0, pad_width), mode='constant', constant_values=0.0)
    else:
        # Fallback if no patches exist
        prototypes = np.zeros((n_clusters, feats.shape[-1]))
        weights = np.zeros(n_clusters)
        weights[0] = 1.0
        medoids = np.zeros((n_clusters, feats.shape[-1]))
        
    # L2 normalize each prototype and medoid vector
    norms_proto = np.linalg.norm(prototypes, axis=1, keepdims=True) + 1e-8
    prototypes = prototypes / norms_proto
    
    norms_med = np.linalg.norm(medoids, axis=1, keepdims=True) + 1e-8
    medoids = medoids / norms_med
    
    # 3. Random-pool baseline (select min(n_clusters, n_samples) random patches)
    if n_samples > 0:
        rng = np.random.default_rng(seed)
        # Select n_clusters_actual random indices, then pad if needed
        indices = rng.choice(n_samples, size=n_clusters_actual, replace=False)
        random_feats = feats[indices]
        random_mean = random_feats.mean(axis=0)
        random_mean = random_mean / (np.linalg.norm(random_mean) + 1e-8)
    else:
        random_mean = np.zeros_like(mean_vec)
        
    return mean_vec, prototypes, weights, medoids, random_mean, spatial_compactness

def chamfer_cosine_similarity_batch(q_protos, g_protos_batch):
    # q_protos: [K_q, D]
    # g_protos_batch: [B, K_g, D]
    sim_matrix = np.matmul(q_protos[None, :, :], g_protos_batch.transpose(0, 2, 1))  # [B, K_q, K_g]
    q_to_g = sim_matrix.max(axis=2).mean(axis=1)  # [B]
    g_to_q = sim_matrix.max(axis=1).mean(axis=1)  # [B]
    return 0.5 * (q_to_g + g_to_q)

def weighted_chamfer_cosine_similarity_batch(q_protos, q_weights, g_protos_batch, g_weights_batch):
    # q_protos: [K_q, D]
    # q_weights: [K_q]
    # g_protos_batch: [B, K_g, D]
    # g_weights_batch: [B, K_g]
    sim_matrix = np.matmul(q_protos[None, :, :], g_protos_batch.transpose(0, 2, 1))  # [B, K_q, K_g]
    q_to_g = np.sum(sim_matrix.max(axis=2) * q_weights[None, :], axis=1)  # [B]
    g_to_q = np.sum(sim_matrix.max(axis=1) * g_weights_batch, axis=1)  # [B]
    return 0.5 * (q_to_g + g_to_q)

def sinkhorn_cosine_similarity_batch(q_protos, q_weights, g_protos_batch, g_weights_batch, epsilon=0.05, max_iter=100):
    # q_protos: [K_q, D]
    # q_weights: [K_q]
    # g_protos_batch: [B, K_g, D]
    # g_weights_batch: [B, K_g]
    sim_matrix = np.matmul(q_protos[None, :, :], g_protos_batch.transpose(0, 2, 1))  # [B, K_q, K_g]
    C = 1.0 - sim_matrix
    C = np.maximum(C, 0.0)
    K_kernel = np.exp(-C / epsilon)
    B = g_protos_batch.shape[0]
    K_q = q_protos.shape[0]
    
    u = np.ones((B, K_q)) / K_q
    for _ in range(max_iter):
        denom = np.matmul(K_kernel.transpose(0, 2, 1), u[:, :, None])[:, :, 0]
        v = g_weights_batch / (denom + 1e-8)
        denom_u = np.matmul(K_kernel, v[:, :, None])[:, :, 0]
        u = q_weights[None, :] / (denom_u + 1e-8)
        
    P = u[:, :, None] * K_kernel * v[:, None, :]
    cost = np.sum(P * C, axis=(1, 2))
    return 1.0 - cost

def parse_args():
    parser = argparse.ArgumentParser(description="W8Yi Suite Paper 4: Region-Prototype Retrieval Benchmark")
    parser.add_argument("--cohort", type=str, required=True, choices=["kidney", "lung"],
                        help="Cohort family to evaluate ('kidney' or 'lung')")
    parser.add_argument("--k", type=int, default=10,
                        help="Number of prototypes (clusters) per WSI")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for clustering and bootstrapping")
    parser.add_argument("--data_dir", type=str, default="/home/minhtt/Gmmamba_ours/data",
                        help="Path to the datasets feature directory")
    parser.add_argument("--split_dir", type=str, default="/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/common/splits",
                        help="Path to splits folder")
    parser.add_argument("--num_boot", type=int, default=2000,
                        help="Number of bootstrap resamples for significance testing")
    return parser.parse_args()

def chamfer_cosine_similarity(q_protos, g_protos):
    """Compute symmetric Chamfer cosine similarity between query and gallery prototypes."""
    # Cosine similarity matrix between query and gallery prototypes
    # Both are L2-normalized: shape [K_q, D] and [K_g, D]
    sim_matrix = np.dot(q_protos, g_protos.T)  # Shape: [K_q, K_g]
    
    # Asymmetric Chamfer similarities
    q_to_g = sim_matrix.max(axis=1).mean()
    g_to_q = sim_matrix.max(axis=0).mean()
    
    # Symmetric Chamfer similarity
    return 0.5 * (q_to_g + g_to_q)

def weighted_chamfer_cosine_similarity(q_protos, q_weights, g_protos, g_weights):
    """Compute symmetric weighted Chamfer cosine similarity between query and gallery prototypes."""
    sim_matrix = np.dot(q_protos, g_protos.T)  # Shape: [K_q, K_g]
    
    # Asymmetric weighted Chamfer similarities
    q_to_g = np.sum(sim_matrix.max(axis=1) * q_weights)
    g_to_q = np.sum(sim_matrix.max(axis=0) * g_weights)
    
    # Symmetric weighted Chamfer similarity (Bugfix: correct q_to_g addition)
    return 0.5 * (q_to_g + g_to_q)

def sinkhorn_cosine_similarity(q_protos, q_weights, g_protos, g_weights, epsilon=0.05, max_iter=100):
    """Compute symmetric entropic Optimal Transport (Sinkhorn Distance) similarity between query and gallery prototypes."""
    # Cosine distance matrix: C = 1.0 - CosineSimilarity
    sim_matrix = np.dot(q_protos, g_protos.T)  # Shape: [K_q, K_g]
    C = 1.0 - sim_matrix
    C = np.maximum(C, 0.0)  # Handle minor floating point precision underflow
    
    # Gibbs kernel
    K = np.exp(-C / epsilon)
    
    # Sinkhorn scaling iterations
    u = np.ones_like(q_weights) / len(q_weights)
    for _ in range(max_iter):
        denominator = np.dot(K.T, u)
        v = g_weights / (denominator + 1e-8)
        u = q_weights / (np.dot(K, v) + 1e-8)
        
    P = u[:, None] * K * v[None, :]
    
    # Optimal Transport cost
    cost = np.sum(P * C)
    
    # Return similarity (1 - cost)
    return 1.0 - cost

def evaluate_retrieval(queries, gallery, cache, metric_type="prototype", alpha=0.5):
    """Evaluate retrieval metrics for a set of queries and gallery.
    
    metric_type: 'mean_pool', 'prototype', 'weighted_prototype', 'medoid', 'hybrid', 'optimal_transport', 'hybrid_sinkhorn', or 'random_pool'
    alpha: weight for hybrid scoring: score = alpha * cosine + (1-alpha) * (chamfer/sinkhorn)
    """
    results = []
    
    # Pre-extract all gallery details to make batched calls fast
    g_ids = gallery["slide_id"].values
    g_labels = gallery["label"].values
    g_patients = gallery["patient_id"].values
    
    # Pre-load all gallery representations once
    g_means = []
    g_protos_list = []
    g_weights_list = []
    g_medoids_list = []
    g_rand_list = []
    
    for g_id in g_ids:
        g_mean, g_protos, g_weights, g_medoids, g_rand, _ = cache[g_id]
        g_means.append(g_mean)
        g_protos_list.append(g_protos)
        g_weights_list.append(g_weights)
        g_medoids_list.append(g_medoids)
        g_rand_list.append(g_rand)
        
    g_means = np.array(g_means)  # [N_g, D]
    g_protos_arr = np.array(g_protos_list)  # [N_g, K, D]
    g_weights_arr = np.array(g_weights_list)  # [N_g, K]
    g_medoids_arr = np.array(g_medoids_list)  # [N_g, K, D]
    g_rand_arr = np.array(g_rand_list)  # [N_g, D]
    
    for q_idx, q_row in queries.iterrows():
        q_id = q_row["slide_id"]
        q_label = q_row["label"]
        q_patient = q_row["patient_id"]
        
        q_mean, q_protos, q_weights, q_medoids, q_rand, _ = cache[q_id]
        
        # Vectorized similarity score computation on FULL gallery (no copies!)
        if metric_type == "mean_pool":
            scores = np.dot(g_means, q_mean)
        elif metric_type == "random_pool":
            scores = np.dot(g_rand_arr, q_rand)
        elif metric_type == "prototype":
            scores = chamfer_cosine_similarity_batch(q_protos, g_protos_arr)
        elif metric_type == "weighted_prototype":
            scores = weighted_chamfer_cosine_similarity_batch(q_protos, q_weights, g_protos_arr, g_weights_arr)
        elif metric_type == "optimal_transport":
            scores = sinkhorn_cosine_similarity_batch(q_protos, q_weights, g_protos_arr, g_weights_arr)
        elif metric_type == "medoid":
            scores = chamfer_cosine_similarity_batch(q_medoids, g_medoids_arr)
        elif metric_type == "hybrid":
            s_cos = np.dot(g_means, q_mean)
            s_chamfer = chamfer_cosine_similarity_batch(q_protos, g_protos_arr)
            scores = alpha * s_cos + (1.0 - alpha) * s_chamfer
        elif metric_type == "hybrid_sinkhorn":
            s_cos = np.dot(g_means, q_mean)
            s_sinkhorn = sinkhorn_cosine_similarity_batch(q_protos, q_weights, g_protos_arr, g_weights_arr)
            scores = alpha * s_cos + (1.0 - alpha) * s_sinkhorn
        else:
            scores = np.zeros(len(g_ids))
            
        # Exclude same patient slides (leakage control) by setting their scores to -inf
        leak_indices = np.where(g_patients == q_patient)[0]
        scores = scores.copy()  # Avoid modifying the stacked arrays
        scores[leak_indices] = -1e9
        
        sorted_indices = np.argsort(-scores)  # Descending order of similarity
        sorted_labels = g_labels[sorted_indices]
        sorted_patients = g_patients[sorted_indices]
        
        # Post-sort filtering to remove patient leakage elements completely from retrieved list
        non_leak_mask = (sorted_patients != q_patient)
        retrieved_labels = sorted_labels[non_leak_mask]
        
        # Calculate Recall@k and Average Precision (AP)
        matches = (retrieved_labels == q_label).astype(int)
        
        recall_1 = int(np.sum(matches[:1]) > 0)
        recall_5 = int(np.sum(matches[:5]) > 0)
        recall_10 = int(np.sum(matches[:10]) > 0)
        
        num_positives = np.sum(matches)
        if num_positives == 0:
            ap = 0.0
        else:
            hit_ranks = np.where(matches == 1)[0] + 1
            precision_at_hits = np.arange(1, len(hit_ranks) + 1) / hit_ranks
            ap = precision_at_hits.mean()
            
        results.append({
            "slide_id": q_id,
            "label": q_label,
            "recall_1": recall_1,
            "recall_5": recall_5,
            "recall_10": recall_10,
            "ap": ap
        })
        
    return pd.DataFrame(results)

def run_bootstrap_test(df_mean, df_proto, num_boot, seed):
    """Paired bootstrap significance test of Metric(Proto) - Metric(Mean-pool)."""
    rng = np.random.default_rng(seed)
    n = len(df_mean)
    
    # Store deltas for mAP and Recall@5
    map_deltas = []
    r5_deltas = []
    
    mean_aps = df_mean["ap"].values
    proto_aps = df_proto["ap"].values
    mean_r5 = df_mean["recall_5"].values
    proto_r5 = df_proto["recall_5"].values
    
    obs_map = proto_aps.mean() - mean_aps.mean()
    obs_r5 = proto_r5.mean() - mean_r5.mean()
    
    for _ in range(num_boot):
        idx = rng.integers(0, n, n)
        d_map = proto_aps[idx].mean() - mean_aps[idx].mean()
        d_r5 = proto_r5[idx].mean() - mean_r5[idx].mean()
        map_deltas.append(d_map)
        r5_deltas.append(d_r5)
        
    map_deltas = np.array(map_deltas)
    r5_deltas = np.array(r5_deltas)
    
    # Compute 95% Confidence Intervals
    map_ci = np.percentile(map_deltas, [2.5, 97.5])
    r5_ci = np.percentile(r5_deltas, [2.5, 97.5])
    
    # Compute two-sided p-values
    map_p = 2.0 * min((map_deltas <= 0).mean(), (map_deltas >= 0).mean())
    map_p = min(1.0, map_p)
    
    r5_p = 2.0 * min((r5_deltas <= 0).mean(), (r5_deltas >= 0).mean())
    r5_p = min(1.0, r5_p)
    
    return {
        "mAP": (obs_map, map_ci, map_p),
        "Recall@5": (obs_r5, r5_ci, r5_p)
    }

def main():
    args = parse_args()
    np.random.seed(args.seed)
    
    # 1. Define cohorts and directories
    if args.cohort == "kidney":
        cohorts = ["TCGA-KICH", "TCGA-KIRC", "TCGA-KIRP"]
        cohort_labels = {"TCGA-KICH": 0, "TCGA-KIRC": 1, "TCGA-KIRP": 2}
    else:
        cohorts = ["TCGA-LUAD", "TCGA-LUSC"]
        cohort_labels = {"TCGA-LUAD": 0, "TCGA-LUSC": 1}
        
    print(f"Initializing retrieval benchmark for cohort family: {args.cohort.upper()}")
    print(f"Selected cohorts: {cohorts}")
    
    # 2. Gather all split entries and paths
    all_slides = []
    slide_paths = {}
    
    for cohort in cohorts:
        split_file = os.path.join(args.split_dir, cohort, "fold_0.csv")
        if not os.path.exists(split_file):
            print(f"Error: Split file not found at {split_file}. Run generate_splits.py first.")
            sys.exit(1)
            
        df = pd.read_csv(split_file)
        df["cohort"] = cohort
        df["label"] = cohort_labels[cohort]
        
        # Check files exist and map paths
        feat_dir = os.path.join(args.data_dir, cohort, "features")
        for idx, row in df.iterrows():
            slide_id = row["slide_id"]
            h5_path = os.path.join(feat_dir, f"{slide_id}.h5")
            if os.path.exists(h5_path):
                all_slides.append({
                    "slide_id": slide_id,
                    "patient_id": row["patient_id"],
                    "cohort": cohort,
                    "label": row["label"]
                })
                slide_paths[slide_id] = h5_path
                
    slides_df = pd.DataFrame(all_slides)
    print(f"Total verified slides available on disk: {len(slides_df)}")
    if len(slides_df) == 0:
        print("No feature files found on disk. Please verify the directories.")
        sys.exit(1)
        
    # 3. Cache slide representations (Mean-pool, prototypes, weights, medoids, random-pool, compactness)
    print(f"\nCaching representations (Mean-pool + K-Means with K={args.k}) for {len(slides_df)} slides in parallel...")
    cache = {}
    tasks = [(row["slide_id"], slide_paths[row["slide_id"]], args.k, args.seed) for idx, row in slides_df.iterrows()]
    
    with ProcessPoolExecutor(max_workers=8) as executor:
        results = list(tqdm(executor.map(process_one_slide, tasks), total=len(tasks)))
        
    compactness_vals = []
    for slide_id, mean_vec, protos, weights, medoids, random_mean, compactness in results:
        cache[slide_id] = (mean_vec, protos, weights, medoids, random_mean, compactness)
        if compactness > 0:
            compactness_vals.append(compactness)
            
    avg_compactness = np.mean(compactness_vals) if compactness_vals else 0.0
    print(f"Average spatial compactness (mean cluster coordinate radius): {avg_compactness:.2f} pixels")
        
    # 4. Evaluate across 5 folds
    print("\nRunning 5-fold evaluation...")
    methods = [
        "mean_pool", "random_pool", "prototype", "weighted_prototype", 
        "optimal_transport", "medoid", "hybrid_0.3", "hybrid_0.5", 
        "hybrid_0.7", "hybrid_sinkhorn_0.5"
    ]
    fold_metrics = {m: [] for m in methods}
    pooled_results = {m: [] for m in methods}
    
    for fold in range(5):
        fold_queries = []
        fold_gallery = []
        
        for cohort in cohorts:
            split_file = os.path.join(args.split_dir, cohort, f"fold_{fold}.csv")
            df = pd.read_csv(split_file)
            df["label"] = cohort_labels[cohort]
            
            # Map slides to query (test) and gallery (train + val)
            # Only keep slides that exist on disk
            df = df[df["slide_id"].isin(slide_paths.keys())]
            
            q_part = df[df["split"] == "test"].copy()
            g_part = df[df["split"].isin(["train", "val"])].copy()
            
            fold_queries.append(q_part)
            fold_gallery.append(g_part)
            
        queries_df = pd.concat(fold_queries, ignore_index=True)
        gallery_df = pd.concat(fold_gallery, ignore_index=True)
        
        # Evaluate all methods
        res_mp = evaluate_retrieval(queries_df, gallery_df, cache, metric_type="mean_pool")
        res_rp = evaluate_retrieval(queries_df, gallery_df, cache, metric_type="random_pool")
        res_pt = evaluate_retrieval(queries_df, gallery_df, cache, metric_type="prototype")
        res_wpt = evaluate_retrieval(queries_df, gallery_df, cache, metric_type="weighted_prototype")
        res_ot = evaluate_retrieval(queries_df, gallery_df, cache, metric_type="optimal_transport")
        res_med = evaluate_retrieval(queries_df, gallery_df, cache, metric_type="medoid")
        res_h03 = evaluate_retrieval(queries_df, gallery_df, cache, metric_type="hybrid", alpha=0.3)
        res_h05 = evaluate_retrieval(queries_df, gallery_df, cache, metric_type="hybrid", alpha=0.5)
        res_h07 = evaluate_retrieval(queries_df, gallery_df, cache, metric_type="hybrid", alpha=0.7)
        res_hs05 = evaluate_retrieval(queries_df, gallery_df, cache, metric_type="hybrid_sinkhorn", alpha=0.5)
        
        for method, res in [("mean_pool", res_mp), ("random_pool", res_rp), ("prototype", res_pt),
                            ("weighted_prototype", res_wpt), ("optimal_transport", res_ot), 
                            ("medoid", res_med), ("hybrid_0.3", res_h03), ("hybrid_0.5", res_h05), 
                            ("hybrid_0.7", res_h07), ("hybrid_sinkhorn_0.5", res_hs05)]:
            fold_metrics[method].append({
                "Recall@1": res["recall_1"].mean(),
                "Recall@5": res["recall_5"].mean(),
                "Recall@10": res["recall_10"].mean(),
                "mAP": res["ap"].mean()
            })
            pooled_results[method].append(res)
        
    # Aggregate fold metrics
    print("\n" + "="*70)
    print(f"5-FOLD RESULTS FOR {args.cohort.upper()} (K={args.k})")
    print("="*70)
    
    method_names = {
        "mean_pool": "Mean-pool Cosine (Baseline)",
        "random_pool": f"Random-pool Cosine (K={args.k} Patches)",
        "prototype": "Region-Prototype (Ours - Chamfer)",
        "weighted_prototype": "Weighted Region-Prototype (Ours - Weighted Chamfer)",
        "optimal_transport": "Optimal Transport / EMD (Ours - Sinkhorn Distance)",
        "medoid": "Yottixel-style Medoid Cosine (Baseline)",
        "hybrid_0.3": "Hybrid α=0.3 (30% cosine + 70% Chamfer)",
        "hybrid_0.5": "Hybrid α=0.5 (50/50 Chamfer)",
        "hybrid_0.7": "Hybrid α=0.7 (70% cosine + 30% Chamfer)",
        "hybrid_sinkhorn_0.5": "Hybrid Sinkhorn α=0.5 (50/50 Sinkhorn)",
    }
    
    for method in methods:
        name = method_names.get(method, method)
        df_m = pd.DataFrame(fold_metrics[method])
        print(f"\n--- {name} ---")
        for col in ["Recall@1", "Recall@5", "Recall@10", "mAP"]:
            print(f"{col:<10}: {df_m[col].mean():.4f} ± {df_m[col].std():.4f}")
            
    # 5. Run Paired Bootstrap Significance Testing on Pooled Queries
    pooled_mp = pd.concat(pooled_results["mean_pool"], ignore_index=True)
    
    print("\nRunning significance testing via paired bootstrapping (N=2000 resamples)...")
    print("\n" + "="*70)
    print("PAIRED SIGNIFICANCE TEST SUMMARY (Method - Mean-pool)")
    print("="*70)
    
    # Test each method against mean-pool baseline
    for method in ["random_pool", "prototype", "weighted_prototype", "optimal_transport", "medoid", "hybrid_0.3", "hybrid_0.5", "hybrid_0.7", "hybrid_sinkhorn_0.5"]:
        pooled_m = pd.concat(pooled_results[method], ignore_index=True)
        boot_results = run_bootstrap_test(pooled_mp, pooled_m, args.num_boot, args.seed)
        
        print(f"\n>>> {method_names[method]} vs Mean-pool:")
        for metric, (obs, ci, p_val) in boot_results.items():
            sig_str = "✅ SIGNIFICANT" if p_val < 0.05 else "❌ NOT SIGNIFICANT"
            print(f"  {metric}: Δ={obs:+.4f}, CI=[{ci[0]:.4f}, {ci[1]:.4f}], p={p_val:.4f} ({sig_str})")
            
    # 6. Latency Profiling
    print("\n" + "="*70)
    print("SEARCH LATENCY PROFILE SUMMARY (100 random queries vs 500 gallery slides)")
    print("="*70)
    import time
    
    rng = np.random.default_rng(args.seed)
    q_subset = slides_df.sample(n=min(100, len(slides_df)), random_state=args.seed)
    g_subset = slides_df.sample(n=min(500, len(slides_df)), random_state=args.seed)
    
    # Pre-extract gallery arrays for fast batched operations
    g_means_bf = []
    g_protos_bf = []
    g_weights_bf = []
    g_feats_bf = []
    
    print("Pre-loading gallery features for latency benchmarking...")
    for _, g_row in g_subset.iterrows():
        g_id = g_row["slide_id"]
        g_mean, g_protos, g_weights, _, _, _ = cache[g_id]
        g_means_bf.append(g_mean)
        g_protos_bf.append(g_protos)
        g_weights_bf.append(g_weights)
        
        # Load and normalize features for brute-force baseline (read max 250 patches to speed up I/O)
        g_feats = load_slide_features(slide_paths[g_id], max_patches=250)
        g_norm = g_feats / (np.linalg.norm(g_feats, axis=1, keepdims=True) + 1e-8)
        g_feats_bf.append(g_norm[:250])
        
    g_means_bf = np.array(g_means_bf)          # [500, D]
    g_protos_bf = np.array(g_protos_bf)        # [500, K, D]
    g_weights_bf = np.array(g_weights_bf)      # [500, K]
    
    t_mp = 0.0
    t_ch = 0.0
    t_sk = 0.0
    t_bf = 0.0
    
    for _, q_row in q_subset.iterrows():
        q_id = q_row["slide_id"]
        q_mean, q_protos, q_weights, _, _, _ = cache[q_id]
        
        # Mean-pool
        t0 = time.time()
        _ = np.dot(g_means_bf, q_mean)
        t_mp += time.time() - t0
        
        # Chamfer
        t0 = time.time()
        _ = chamfer_cosine_similarity_batch(q_protos, g_protos_bf)
        t_ch += time.time() - t0
        
        # Sinkhorn
        t0 = time.time()
        _ = sinkhorn_cosine_similarity_batch(q_protos, q_weights, g_protos_bf, g_weights_bf)
        t_sk += time.time() - t0
        
        # Brute-force patch matching (matching first 250 patches to simulate full sequence search)
        t0 = time.time()
        q_feats = load_slide_features(slide_paths[q_id], max_patches=250)
        q_norm = q_feats / (np.linalg.norm(q_feats, axis=1, keepdims=True) + 1e-8)
        q_norm_sub = q_norm[:250]
        for g_norm_sub in g_feats_bf:
            sims = np.dot(q_norm_sub, g_norm_sub.T)
            _ = sims.max(axis=1).mean()
        t_bf += time.time() - t0
        
    avg_t_mp = (t_mp * 1000) / len(q_subset)
    avg_t_ch = (t_ch * 1000) / len(q_subset)
    avg_t_sk = (t_sk * 1000) / len(q_subset)
    avg_t_bf = (t_bf * 1000) / len(q_subset)
    
    print(f"Mean-pool Cosine            : {avg_t_mp:.2f} ms")
    print(f"Chamfer Prototype           : {avg_t_ch:.2f} ms")
    print(f"Optimal Transport (Sinkhorn): {avg_t_sk:.2f} ms")
    print(f"Brute-force (250 patches)   : {avg_t_bf:.2f} ms")
        
    # Write summary log for gate validation
    log_dir = "/home/minhtt/Gmmamba_ours/Meta_Ours/w8yi_suite/docs/logs"
    os.makedirs(log_dir, exist_ok=True)
    summary_path = os.path.join(log_dir, f"P4_kill_switch_{args.cohort}_K{args.k}.txt")
    with open(summary_path, "w") as f:
        f.write(f"Cohort family: {args.cohort.upper()} | K={args.k}\n")
        f.write(f"Number of slides: {len(slides_df)}\n")
        f.write(f"Average spatial compactness: {avg_compactness:.2f} pixels\n")
        f.write(f"Latency profile (mp, ch, sk, bf): {avg_t_mp:.2f}ms, {avg_t_ch:.2f}ms, {avg_t_sk:.2f}ms, {avg_t_bf:.2f}ms\n")
        f.write("="*70 + "\n")
        for method in methods:
            f.write(f"\n--- {method_names[method]} ---\n")
            df_m = pd.DataFrame(fold_metrics[method])
            for col in ["Recall@1", "Recall@5", "Recall@10", "mAP"]:
                f.write(f"{col}: {df_m[col].mean():.4f} ± {df_m[col].std():.4f}\n")
        f.write("\n" + "="*70 + "\n")
        f.write("Bootstrap Significance Tests (Method - Mean-pool):\n")
        for method in ["random_pool", "prototype", "weighted_prototype", "optimal_transport", "medoid", "hybrid_0.3", "hybrid_0.5", "hybrid_0.7", "hybrid_sinkhorn_0.5"]:
            pooled_m = pd.concat(pooled_results[method], ignore_index=True)
            boot_results = run_bootstrap_test(pooled_mp, pooled_m, args.num_boot, args.seed)
            f.write(f"\n>>> {method}:\n")
            for metric, (obs, ci, p_val) in boot_results.items():
                f.write(f"  {metric}: Delta={obs:+.4f}, CI=[{ci[0]:.4f}, {ci[1]:.4f}], p={p_val:.4f}\n")
            
    print(f"\nSummary logged to: {summary_path}")

if __name__ == "__main__":
    main()
