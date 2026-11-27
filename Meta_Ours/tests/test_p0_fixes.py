"""
test_p0_fixes.py — Regression locks for the P0 integrity fixes (2026-08).

Each test pins one fix so future refactors cannot silently reintroduce the
bug. See experiments/runbooks/P1_MULTISEED_RUNBOOK.md §1 for the fix table.

Tests are CPU-only and import-guarded so they run in any environment;
mamba-dependent behavior is locked via source-level assertions instead of
GPU forwards.
"""
import json
import os
import re
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
META_OURS = os.path.dirname(HERE)
REPO = os.path.dirname(META_OURS)
for p in (META_OURS, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)


# ────────────────────────────────────────────────────────────────────────────
# B6 — IMM mask_ratio=0 must disable masking entirely (source-level lock;
#      behavioral forward requires CUDA Mamba kernels).
# ────────────────────────────────────────────────────────────────────────────

def test_imm_masking_source_lock():
    src_path = os.path.join(REPO, "GMMamba", "GMMamba", "models", "IMM.py")
    with open(src_path) as f:
        src = f.read()
    assert "max(1," not in src, \
        "IMM masking reintroduced the max(1, ...) bug: mask_ratio=0 would mask 1 patch"
    m = re.search(r"n_masked > 0 and len_ins > 1", src)
    assert m, "IMM masking guard 'n_masked > 0' is missing"


def _masking_reference(mask_ratio, len_ins):
    """Mirror of the fixed IMM masking block (kept in sync by the source lock)."""
    sorted_indices = torch.arange(len_ins)
    n_masked = int(mask_ratio * len_ins)
    mask = torch.ones(len_ins, dtype=torch.bool)
    if n_masked > 0 and len_ins > 1:
        mask[sorted_indices[-n_masked:]] = False
    return int(mask.sum())


@pytest.mark.parametrize("ratio,n,expected_kept", [
    (0.0, 50, 50),   # B6: zero ratio masks nothing
    (0.3, 50, 35),   # unchanged historical behavior
    (0.2, 7, 6),
    (0.3, 1, 1),     # len_ins==1 guard intact
])
def test_imm_masking_semantics(ratio, n, expected_kept):
    assert _masking_reference(ratio, n) == expected_kept


# ────────────────────────────────────────────────────────────────────────────
# B7 — AHGR weights must respect [w_min, w_max] AT APPLICATION TIME.
# ────────────────────────────────────────────────────────────────────────────

def _make_ahgr(**kw):
    from models.AHGR_module import AHGRModule
    defaults = dict(embed_dim=32, n_classes=2, alpha=0.5, beta=0.3,
                    w_min=0.5, w_max=2.0, temperature=1.0,
                    entropy_mode="linear", enabled=True,
                    use_random_routing=False, identity_mode=False)
    defaults.update(kw)
    return AHGRModule(**defaults)


def test_ahgr_weights_bounded_after_normalization():
    torch.manual_seed(0)
    m = _make_ahgr()
    for _ in range(20):
        h = torch.randn(1, 10, 32) * 10.0
        _, aux = m(h, return_aux=True)
        w = aux["weight"]
        assert w.min().item() >= 0.5 - 1e-5, f"bound violated below: {w.min()}"
        assert w.max().item() <= 2.0 + 1e-5, f"bound violated above: {w.max()}"


def test_ahgr_identity_control_is_exact_passthrough():
    torch.manual_seed(1)
    m = _make_ahgr(identity_mode=True)
    h = torch.randn(1, 8, 32)
    h_prime, aux = m(h, return_aux=True)
    assert torch.equal(h_prime, h), "identity control must not alter embeddings"
    # Documented semantics: aux reports the ORIGINAL learned w for logging;
    # the APPLIED weight is forced to 1 (hence exact passthrough above).
    assert aux is not None and torch.isfinite(aux["weight"]).all()


def test_ahgr_disabled_is_strict_passthrough():
    m = _make_ahgr(enabled=False)
    h = torch.randn(1, 8, 32)
    out = m(h)
    assert torch.equal(out, h)


def test_ahgr_single_group_no_nan():
    torch.manual_seed(2)
    m = _make_ahgr()
    h = torch.randn(1, 1, 32)
    out, aux = m(h, return_aux=True)
    assert torch.isfinite(out).all()
    # single group: normalization skipped, clamp still applied
    assert aux["weight"].shape == (1, 1)


# ────────────────────────────────────────────────────────────────────────────
# B11 — Dataset loader strips the H5 singleton batch dim ([1,N,D] → [N,D]).
# ────────────────────────────────────────────────────────────────────────────

def test_h5file_dataset_strips_singleton_batch_dim(tmp_path):
    from datasets.toloda_datasets import h5file_Dataset
    import h5py

    n, d = 40, 16
    feats = np.random.rand(1, n, d).astype(np.float32)     # stored WITH batch dim
    coords = np.random.randint(0, 100_000, size=(1, n, 2)).astype(np.int64)

    stem = "slideA"
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    with h5py.File(feat_dir / f"{stem}.h5", "w") as f:
        f.create_dataset("features", data=feats)
        f.create_dataset("coords", data=coords)

    csv_path = tmp_path / "split.csv"
    pd.DataFrame({
        "train": [stem], "train_label": [1],
        "val": [stem], "val_label": [0],
        "test": [stem], "test_label": [0],
    }).to_csv(csv_path, index=False)

    ds = h5file_Dataset(str(csv_path), str(feat_dir), "train")
    got_coords, got_feats, label, path = ds[0]

    assert got_feats.shape == (n, d), f"expected [N,D], got {tuple(got_feats.shape)}"
    assert got_coords.shape == (n, 2), f"expected [N,2], got {tuple(got_coords.shape)}"
    # contract downstream demands exact int64 coords — never coerced
    assert torch.as_tensor(got_coords).dtype == torch.int64
    assert label == 1


def test_h5file_dataset_plain_nd_untouched(tmp_path):
    """H5 already stored as [N,D] must pass through unmodified."""
    from datasets.toloda_datasets import h5file_Dataset
    import h5py

    n, d = 12, 8
    stem = "slideB"
    feat_dir = tmp_path / "features"
    feat_dir.mkdir()
    with h5py.File(feat_dir / f"{stem}.h5", "w") as f:
        f.create_dataset("features", data=np.random.rand(n, d).astype(np.float32))
        f.create_dataset("coords", data=np.random.randint(0, 1000, size=(n, 2)).astype(np.int64))

    csv_path = tmp_path / "split.csv"
    pd.DataFrame({
        "train": [stem], "train_label": [0],
        "val": [stem], "val_label": [0],
        "test": [stem], "test_label": [0],
    }).to_csv(csv_path, index=False)

    ds = h5file_Dataset(str(csv_path), str(feat_dir), "train")
    c, f_, _, _ = ds[0]
    assert f_.shape == (n, d) and c.shape == (n, 2)


# ────────────────────────────────────────────────────────────────────────────
# B5 — common_evaluator: post-P0 metric contract keys + patient aggregation.
# ────────────────────────────────────────────────────────────────────────────

def test_evaluator_post_p0_contract_keys():
    sys.path.insert(0, REPO)
    from common_evaluator import evaluate_predictions_csv

    with tempfile.TemporaryDirectory() as tmp:
        df = pd.DataFrame({
            "slide_id": [f"s{i}" for i in range(6)],
            "label": [0, 1, 0, 1, 0, 1],
            "prob": [0.1, 0.9, 0.2, 0.8, 0.3, 0.95],
            "patient_id": ["P0", "P1", "P2", "P3", "P4", "P5"],
        })
        pred_csv = os.path.join(tmp, "p.csv")
        split_csv = os.path.join(tmp, "s.csv")
        df.to_csv(pred_csv, index=False)
        df[["slide_id", "patient_id"]].to_csv(split_csv, index=False)

        m = evaluate_predictions_csv(pred_csv, split_csv, split="test")
        for key in ("slide_auc", "slide_brier", "slide_nll",
                    "patient_auc", "patient_brier", "patient_nll", "patient_n"):
            assert key in m, f"missing post-P0 contract key: {key}"
        assert m["patient_n"] == 6


def test_evaluator_patient_mean_aggregation():
    sys.path.insert(0, REPO)
    from common_evaluator import evaluate_predictions_csv

    with tempfile.TemporaryDirectory() as tmp:
        # Patient P0 has two slides: probs 0.2 and 0.4 → mean 0.3
        df = pd.DataFrame({
            "slide_id": ["s0", "s1", "s2"],
            "label": [0, 0, 1],
            "prob": [0.2, 0.4, 0.9],
            "patient_id": ["P0", "P0", "P1"],
        })
        pred_csv = os.path.join(tmp, "p.csv")
        split_csv = os.path.join(tmp, "s.csv")
        df.to_csv(pred_csv, index=False)
        df[["slide_id", "patient_id"]].to_csv(split_csv, index=False)

        m = evaluate_predictions_csv(pred_csv, split_csv, split="test")
        assert m["patient_n"] == 2
        # perfect separation at patient level (0.3 vs 0.9) → AUC 1.0
        assert abs(m["patient_auc"] - 1.0) < 1e-9


# ────────────────────────────────────────────────────────────────────────────
# B10 — Resume config matching excludes volatile flags (force_rerun).
# ────────────────────────────────────────────────────────────────────────────

def _resume_config_matches(stored_cfg, current_args_vars):
    """Mirror of run_fold's comparison logic (keep in sync)."""
    current_cfg = dict(current_args_vars)
    current_cfg.pop("force_rerun", None)
    return (
        isinstance(stored_cfg, dict)
        and all(stored_cfg.get(k) == v for k, v in current_cfg.items())
    )


def test_resume_config_yaml_roundtrip_matches():
    args = SimpleNamespace(
        fold=0, seed=42, epoch=100, use_swa=False, label_smoothing=0.0,
        grouping_cache_dir=None, force_rerun=False,
    )
    stored = vars(args).copy()
    stored.pop("force_rerun", None)
    stored.update(feature_dim=1536, method="HIER-MIL", mamba_backend="native")
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "config.yaml")
        with open(p, "w") as f:
            yaml.dump(stored, f)
        with open(p) as f:
            loaded = yaml.safe_load(f)
    assert _resume_config_matches(loaded, vars(args))


def test_resume_config_mismatch_detected():
    args = SimpleNamespace(fold=0, seed=42, use_swa=False)
    stored = {"fold": 0, "seed": 43}          # different seed
    assert not _resume_config_matches(stored, vars(args))
    assert not _resume_config_matches(None, vars(args))


def test_resume_config_ignores_force_rerun_flag_value():
    """--force_rerun runs must still be skippable on the next identical call."""
    stored = {"fold": 0, "seed": 42}
    current = {"fold": 0, "seed": 42, "force_rerun": True}
    assert _resume_config_matches(stored, current)


# ────────────────────────────────────────────────────────────────────────────
# B8 — GRACE beta effective: warm-up gate, monotone ramp, never above target.
# ────────────────────────────────────────────────────────────────────────────

def test_grace_beta_eff_schedule():
    from core_ours import _grace_beta_eff
    assert _grace_beta_eff(1.0, 0, 5, 5) == 0.0          # inside warm-up
    assert _grace_beta_eff(1.0, 4, 5, 5) == 0.0
    v5 = _grace_beta_eff(1.0, 5, 5, 5)
    v7 = _grace_beta_eff(1.0, 7, 5, 5)
    v99 = _grace_beta_eff(1.0, 99, 5, 5)
    assert 0.0 < v5 < v7 <= v99 <= 1.0                   # monotone, bounded
    assert v99 == 1.0                                     # ramp completes
    assert _grace_beta_eff(0.0, 50, 5, 5) == 0.0         # disabled target


# ────────────────────────────────────────────────────────────────────────────
# B4 — Deterministic seeding flags.
# ────────────────────────────────────────────────────────────────────────────

def test_seed_everything_deterministic_flags():
    try:
        import run_ours  # noqa: F401  (requires mamba stack)
    except Exception:
        pytest.skip("run_ours imports require the mamba vendor stack")
    run_ours.seed_everything(42)
    assert os.environ.get("PYTHONHASHSEED") == "42"
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
