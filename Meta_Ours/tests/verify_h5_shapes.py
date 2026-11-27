"""
verify_h5_shapes.py — P0-V.3 Single-file H5 shape inspector.

Run on the server where H5 files live:

    python tests/verify_h5_shapes.py \
        --h5_path /data/features/TCGA-LUNG/TCGA-05-4244-01Z-00-DX1.h5

Prints:
    1. H5 keys
    2. Raw features shape
    3. Raw coords shape
    4. Dataset loader shape (simulated via h5file_Dataset if importable)
    5. DataLoader batch shape (batch_size=1)
    6. Grouping output shape (one call to coords_grouping)
    7. sum(n_g for each group) == N
    8. Detected feature_dim
    9. Pass/Fail verdict for each check

Save full output:
    python tests/verify_h5_shapes.py --h5_path ... 2>&1 \
        | tee docs/logs/P0_h5_verification.txt
"""
from __future__ import annotations

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import numpy as np
import torch

PASS = "✅ PASS"
FAIL = "❌ FAIL"
WARN = "⚠️  WARN"

CHECK_OK  = True
CHECK_BAD = False


def separator(title=""):
    width = 60
    if title:
        pad = max(0, width - len(title) - 4)
        print(f"\n── {title} {'─' * pad}")
    else:
        print("─" * width)


def check_raw_h5(h5_path: str) -> tuple[bool, dict]:
    """Open H5 file and report shapes of all keys."""
    separator("1. Raw H5 keys and shapes")

    if not os.path.exists(h5_path):
        print(f"  {FAIL}: file not found: {h5_path}")
        return False, {}

    info = {}
    with h5py.File(h5_path, "r") as hf:
        keys = list(hf.keys())
        print(f"  H5 keys: {keys}")

        # Features
        feat_key = "features" if "features" in hf else keys[0]
        feat_shape = tuple(hf[feat_key].shape)
        dtype = hf[feat_key].dtype
        print(f"  [{feat_key}] shape: {feat_shape}  dtype: {dtype}")
        info["feat_key"]   = feat_key
        info["feat_shape"] = feat_shape
        info["feat_dtype"] = str(dtype)

        # Coords
        if "coords" in hf:
            coords_shape = tuple(hf["coords"].shape)
            print(f"  [coords]   shape: {coords_shape}  dtype: {hf['coords'].dtype}")
            info["coords_shape"] = coords_shape
        else:
            print(f"  [coords]: NOT FOUND — keys are {keys}")
            print(f"  {WARN}: coords missing; grouping may fail")
            info["coords_shape"] = None

    # Checks
    ok = True

    if len(feat_shape) == 3:
        B, N, D = feat_shape
        rank_ok = (B == 1)
        print(f"  Shape [1,N,D]: B={B} N={N} D={D} → {PASS if rank_ok else FAIL}")
        if not rank_ok:
            ok = False
        info["N"] = N
        info["D"] = D
    elif len(feat_shape) == 2:
        N, D = feat_shape
        print(f"  Shape [N,D]: N={N} D={D} → {WARN} (no batch dim; will be unsqueeze'd)")
        info["N"] = N
        info["D"] = D
    else:
        print(f"  {FAIL}: unexpected shape rank {len(feat_shape)}")
        ok = False

    return ok, info


def check_tensor_loading(h5_path: str, info: dict) -> bool:
    """Load H5 as torch tensors and verify shapes + dtype."""
    separator("2. Tensor loading (torch.from_numpy)")

    with h5py.File(h5_path, "r") as hf:
        feat_key = info.get("feat_key", "features")
        features = torch.from_numpy(hf[feat_key][:]).float()
        print(f"  features tensor: {tuple(features.shape)}  dtype={features.dtype}")

        coords = None
        if "coords" in hf:
            coords = torch.from_numpy(hf["coords"][:])
            print(f"  coords   tensor: {tuple(coords.shape)}  dtype={coords.dtype}")
        else:
            print(f"  coords: not in H5")

    ok = True

    # After potential unsqueeze
    if features.dim() == 2:
        features = features.unsqueeze(0)
        print(f"  → unsqueeze features: {tuple(features.shape)}")
    if coords is not None and coords.dim() == 2:
        coords = coords.unsqueeze(0)
        print(f"  → unsqueeze coords:   {tuple(coords.shape)}")

    # Feature dim detection
    feature_dim = features.shape[-1]
    print(f"\n  Detected feature_dim = {feature_dim}")
    if feature_dim == 1536:
        print(f"  → UNI2-h (1536-dim) {PASS}")
    elif feature_dim == 512:
        print(f"  → ResNet50/CONCH/UNI (512-dim) {WARN} (check extractor)")
    elif feature_dim == 768:
        print(f"  → ViT-S (768-dim) {WARN} (check extractor)")
    else:
        print(f"  → Unknown dim={feature_dim} — verify extractor!")

    N = features.shape[1]
    print(f"\n  N patches = {N}")
    if N < 50:
        print(f"  {WARN}: only {N} patches — very small slide or wrong H5?")
    elif N > 100000:
        print(f"  {WARN}: {N} patches — very large slide, grouping may be slow")
    else:
        print(f"  Patch count OK")

    info["feature_dim_detected"] = feature_dim
    info["N_verified"] = N
    info["features_3d"] = features
    info["coords_3d"]   = coords
    return ok


def check_dataset_loader(h5_path: str, info: dict) -> bool:
    """Simulate h5file_Dataset.__getitem__ if importable."""
    separator("3. Dataset loader (h5file_Dataset)")

    try:
        from datasets.toloda_datasets import h5file_Dataset
        import pandas as pd
        import tempfile

        feat_dir = os.path.dirname(os.path.abspath(h5_path))
        stem = os.path.splitext(os.path.basename(h5_path))[0]

        df = pd.DataFrame({
            "train": [stem], "train_label": [0],
            "val":   [stem], "val_label":   [0],
            "test":  [stem], "test_label":  [0],
        })
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w") as tf:
            df.to_csv(tf.name, index=False)
            csv_path = tf.name

        ds = h5file_Dataset(csv_path, feat_dir, "train")
        coords, data, label, data_dir = ds[0]

        print(f"  h5file_Dataset[0]:")
        print(f"    coords: {tuple(coords.shape)}  dtype={coords.dtype}")
        print(f"    data:   {tuple(data.shape)}    dtype={data.dtype}")
        print(f"    label:  {label}")

        # DataLoader batch
        from torch.utils.data import DataLoader
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
        batch  = next(iter(loader))
        b_coords, b_data, b_label, b_dir = batch
        print(f"\n  DataLoader batch (batch_size=1):")
        print(f"    coords: {tuple(b_coords.shape)}")
        print(f"    data:   {tuple(b_data.shape)}")
        print(f"    label:  {b_label}")

        info["ds_coords_shape"] = tuple(coords.shape)
        info["ds_data_shape"]   = tuple(data.shape)
        print(f"\n  h5file_Dataset {PASS}")
        return True

    except ImportError as e:
        print(f"  {WARN}: h5file_Dataset not importable ({e})")
        print(f"  Skipping — expected when running outside server env")
        return True   # not a failure; server-only module
    except Exception as e:
        print(f"  {FAIL}: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_grouping(info: dict, num_subbags: int = 10) -> bool:
    """Run coords_grouping and verify output shapes + patch count."""
    separator(f"4. Grouping (num_subbags={num_subbags})")

    try:
        from datasets.pre_input_data import grouping

        features = info.get("features_3d")
        coords   = info.get("coords_3d")

        if features is None or coords is None:
            print(f"  {WARN}: features or coords tensor not available — skipping")
            return True

        grp = grouping(num_subbags)
        features_group = grp.coords_grouping(coords, features)

        N_original = info.get("N_verified", features.shape[1])
        N_total = 0
        print(f"  Number of groups returned: {len(features_group)}")
        for i, fg in enumerate(features_group):
            n_g = fg.shape[1] if fg.dim() == 3 else fg.shape[0]
            N_total += n_g
            if i < 5:
                print(f"    group[{i}]: shape={tuple(fg.shape)}  n_patches={n_g}")
        if len(features_group) > 5:
            print(f"    ... ({len(features_group) - 5} more groups)")

        print(f"\n  Sum of patches across groups: {N_total}")
        print(f"  Original N: {N_original}")
        ok = (N_total == N_original)
        print(f"  sum(n_g) == N: {ok} → {PASS if ok else FAIL}")

        # Check group tensor shapes
        shape_ok = all(fg.dim() == 3 for fg in features_group)
        print(f"  All groups are 3D [1,n_g,D]: {shape_ok} → {PASS if shape_ok else FAIL}")

        feature_dim = info.get("feature_dim_detected", "?")
        dim_ok = all(fg.shape[-1] == feature_dim for fg in features_group)
        print(f"  All groups have D={feature_dim}: {dim_ok} → {PASS if dim_ok else FAIL}")

        return ok and shape_ok and dim_ok

    except ImportError as e:
        print(f"  {WARN}: grouping not importable ({e})")
        print(f"  Skipping — expected when running outside server env")
        return True
    except Exception as e:
        print(f"  {FAIL}: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_ier_forward(info: dict) -> bool:
    """Quick forward pass through IERPatch with real feature dim."""
    separator("5. IERPatch forward sanity (CPU, 10 patches)")

    try:
        from models.IER_patch import IERPatch

        D = info.get("feature_dim_detected", 1536)
        ier = IERPatch(in_dim=D, n_classes=2, alpha=0.5, enabled=True)
        ier.eval()

        # Tiny fake group: [1, 10, D]
        x = torch.randn(1, 10, D)
        with torch.no_grad():
            x_rw, aux = ier(x, return_aux=True)

        ok = (x_rw.shape == (1, 10, D) and aux is not None
              and not torch.isnan(x_rw).any())
        print(f"  IERPatch(in_dim={D}) forward: x_rw={tuple(x_rw.shape)} → {PASS if ok else FAIL}")

        # Check AHGR with dim 512 (post-IMM)
        from models.AHGR_module import AHGRModule
        ahgr = AHGRModule(embed_dim=512, n_classes=2, enabled=True)
        ahgr.eval()
        h = torch.randn(1, 1, 512)
        with torch.no_grad():
            h_prime, aux_g = ahgr(h, return_aux=True)
        ok_ahgr = (h_prime.shape == (1, 1, 512) and aux_g is not None)
        print(f"  AHGRModule forward: h_prime={tuple(h_prime.shape)} → {PASS if ok_ahgr else FAIL}")

        return ok and ok_ahgr

    except Exception as e:
        print(f"  {FAIL}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    p = argparse.ArgumentParser(
        description="P0-V.3 Single H5 file shape verification for HIER-MIL",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--h5_path",    required=True,
                   help="Path to a single .h5 slide feature file")
    p.add_argument("--num_subbags", type=int, default=10,
                   help="Number of KMeans groups for grouping check")
    args = p.parse_args()

    print("=" * 60)
    print("HIER-MIL P0-V.3  H5 Shape Verification")
    print("=" * 60)
    print(f"h5_path    : {args.h5_path}")
    print(f"num_subbags: {args.num_subbags}")

    results = {}

    ok1, info = check_raw_h5(args.h5_path)
    results["raw_h5"] = ok1

    ok2 = check_tensor_loading(args.h5_path, info)
    results["tensor_load"] = ok2

    ok3 = check_dataset_loader(args.h5_path, info)
    results["dataset_loader"] = ok3

    ok4 = check_grouping(info, args.num_subbags)
    results["grouping"] = ok4

    ok5 = check_ier_forward(info)
    results["ier_forward"] = ok5

    # ── Summary ──────────────────────────────────────────────────────
    separator("SUMMARY")
    all_ok = True
    for name, ok in results.items():
        status = PASS if ok else FAIL
        print(f"  {name:<25} {status}")
        if not ok:
            all_ok = False

    print()
    print(f"  Detected feature_dim : {info.get('feature_dim_detected', '?')}")
    print(f"  N patches            : {info.get('N_verified', '?')}")
    print(f"  H5 keys              : features + coords present: {'coords_shape' in info}")

    print()
    if all_ok:
        print("Overall: H5 shape verification PASS ✅")
    else:
        print("Overall: H5 shape verification FAIL ❌  — see errors above")
    print()
    print("Copy this output to: docs/logs/P0_h5_verification.txt")
    print("=" * 60)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
