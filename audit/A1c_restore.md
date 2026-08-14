# A1c Restore Provenance

## Goal
Restore `IMM.py` to its original, correct bidirectional implementation (BiMamba) and verify its runtime key signature against the P5 ESCA results, ensuring no regression or dirty-tree risk.

## 1. File & Checksum Verification
`sha256sum` outputs:
- `63c96318f3593f30786138ce6ebbd0b858c95e96c27c760684f67a4c96539746  GMMamba/GMMamba/models/IMM.py` (live file)
- `63c96318f3593f30786138ce6ebbd0b858c95e96c27c760684f67a4c96539746  audit/backup/IMM.py.head`
- `e54bfbbdf274ec59de5baa9bd283eb598bb12b998a6bf6639b0d7821b25e179c  audit/backup/IMM.py.current`

Live file == `audit/backup/IMM.py.head` == Git HEAD materialization.

## 2. Source Backup Provenance
- `audit/backup/IMM.py.head` is a byte-for-byte materialization of `git show HEAD:GMMamba/GMMamba/models/IMM.py`.
- `audit/backup/IMM.py.current` is **reconstructed fallback/alias evidence**, NOT a byte-for-byte snapshot of the live file before restore.
- Because the true pre-restore snapshot was not captured before the overwrite, this report records:

  **PRE_RESTORE_EXACT_SNAPSHOT: UNAVAILABLE**

## 3. Reconstructed-Evidence Disclaimer
`audit/backup/IMM.py.current` (sha256 `e54bfb…`) does not equal the HEAD file
(sha256 `63c963…`). It is a reconstructed stand-in, so it must never be
presented as the exact original pre-restore state. Any diff involving it is
"reconstructed-evidence vs HEAD", not "original vs restored". No exact
pre-restore diff is recoverable.

Current authoritative evidence is:
- `audit/A1_backbone.md` (original alias-state audit)
- Checkpoint signatures (`audit/A1b_backbone_chronology.md`)
- Live `IMM.py` hash == HEAD
- Runtime binding resolution inside the `gmmamba` env

## 4. SRMamba Grep Results
- `SRMamba` is imported at the top of the file (`from mamba.mamba_ssm import SRMamba`).
- There is **no** `SRMamba(...)` construction anywhere in `IMM_block`.
- `BiMamba(...)` is called directly at `GMMamba/GMMamba/models/IMM.py:90-97` and `:104-111`.

## 5. Exact Binding Command
Command:
```bash
source scripts/env.sh
conda run -n "$CONDA_ENV" env PYTHONPATH="$PYTHONPATH" MAMBA_BACKEND="$MAMBA_BACKEND" \
  python -c "import models.IMM as m; print('Mamba: ' + getattr(m, 'Mamba', 'None').__module__ + '.' + getattr(m, 'Mamba', 'None').__name__ + '\nBiMamba: ' + m.BiMamba.__module__ + '.' + m.BiMamba.__name__ + '\nSRMamba: ' + getattr(m, 'SRMamba', 'None').__module__ + '.' + getattr(m, 'SRMamba', 'None').__name__)"
```
Output:
```text
Mamba: mamba.mamba_ssm.modules.mamba_simple.Mamba
BiMamba: mamba.mamba_ssm.modules.bimamba.BiMamba
SRMamba: mamba.mamba_ssm.modules.srmamba.SRMamba
```

## 6. CPU Construction Proof
When instantiating `IMM_block` standalone on CPU:
- `torch.cuda.is_initialized() == False`
- `IMM_block` state_dict has exactly 48 keys.
- Exactly 14 `_b` backward keys (BiMamba logic).
- Key names (`A_b_log`, `D_b`, `conv1d_b`, …) match the P5 reference checkpoint.

## 7. Smoke Evidence (Integration Topology Proof)
- **Exact command:** `python Meta_Ours/run_ours.py --fold 0 --split_csv splits/canonical/TCGA-Lung/fold_0.csv --feature_dir data/TCGA-Lung/all_features --dataset TCGA-Lung --n_classes 2 --epoch 2 --seed 42 --use_ier_patch --use_ahgr --patch_aux_gamma 0.1 --group_aux_gamma 0.1 --output_dir results/_smoke/backbone_verify`
- **Metadata contradiction:** the command passes `--dataset TCGA-Lung`, but the recorded `config.yaml` in `results/_smoke/backbone_verify/` used `dataset: TCGA-ESCA`. Therefore this is an **integration topology proof** (code runs end-to-end), NOT a provenance-correct canonical Lung run.
- **Output path:** `results/_smoke/backbone_verify/`
- **Progress:** `epoch 0/2` and `epoch 1/2` completed with no CUDA/serialization error.
- **Metrics output:** Test AUC `0.9470`
- **Why no `best_model.pth`:** `run_ours.py` only saves a checkpoint when `epoch >= 15`; this was a 2-epoch smoke run.

## 8. Quarantine Log (verified exact archive layout)

### 8a. `results/_archive/wrong_backbone/` (5 unidirectional artifacts)
Actual archive root is a FLAT directory. Original relative tree
`results/canonical/TCGA-Lung/...` is NOT preserved under this archive, and one
directory was archived under a renamed name. Exact verified layout:

| Original path | Archived path | Name preserved? |
|---------------|---------------|-----------------|
| `results/canonical/TCGA-Lung/hier_seed42_fold0` | `results/_archive/wrong_backbone/hier_seed42_fold0` | yes |
| `results/canonical/TCGA-Lung/hier_seed42_fold1` | `results/_archive/wrong_backbone/hier_seed42_fold1` | yes |
| `results/canonical/TCGA-Lung/hier_seed42_fold2` | `results/_archive/wrong_backbone/canonical_TCGA-Lung_hier_seed42_fold2` | **NO — renamed/flattened** |
| `results/canonical/TCGA-Lung/ier_seed42_fold0` | `results/_archive/wrong_backbone/ier_seed42_fold0` | yes |
| `results/canonical/TCGA-Lung/uniform_ctrl_seed42_fold0` | `results/_archive/wrong_backbone/uniform_ctrl_seed42_fold0` | yes |

All five source paths and all five archived destinations were verified to exist.
The mapping is recorded in `results/_archive/wrong_backbone/MOVE_LOG.csv`
(columns: `original_path,moved_to,reason`). The `hier_seed42_fold2` archive is
explicitly a flattened/renamed layout; we do NOT pretend the original relative
tree was preserved for it.

### 8b. `results/_archive/interrupted_metadata_or_provenance/` (partial/unprovenanced outputs)
Archive root `results/_archive/interrupted_metadata_or_provenance/` contains a
nested `results/canonical/TCGA-Lung/` tree, i.e. the original relative path
`results/canonical/TCGA-Lung/...` IS preserved under this archive root:

| Archived path (verified present) | Reason |
|----------------------------------|--------|
| `.../interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold0` | missing `--dataset TCGA-Lung` |
| `.../interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold1` | missing `--dataset TCGA-Lung` |
| `.../interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold0_race_condition` | double-launcher race |
| `.../interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold1_race_condition` | double-launcher race |
| `.../interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold0_unauthorized_batch_launch` | unauthorized batch launch |
| `.../interrupted_metadata_or_provenance/results/canonical/TCGA-Lung/hier_seed42_fold1_unauthorized_batch_launch` | unauthorized batch launch |

### 8c. Prelaunch-cleanup quarantine (2026-08-02)
Empty partial dirs `results/canonical/TCGA-Lung/hier_seed42_fold2` and
`hier_seed42_fold3` (created 14:10 by the unauthorized batch launch) were moved
to:
- `results/_archive/prelaunch_partial/results/canonical/TCGA-Lung/hier_seed42_fold2_partial_1785656704`
- `results/_archive/prelaunch_partial/results/canonical/TCGA-Lung/hier_seed42_fold3_partial_1785656704`

Logged in `audit/MOVE_LOG.csv` rows 7–8.

## 9. Conclusion
- Restored executable backbone = **BiMamba bidirectional** (`mamba.mamba_ssm.modules.bimamba.BiMamba`).
- SRMamba is imported but **never constructed** in `IMM_block`.
- P5 ESCA / P6 historical BiMamba checkpoints are topology-compatible with the restored code.
- Canonical unidirectional artifacts are fully quarantined; exact archive layout (including the one renamed dir) is stated in §8, not idealized.
- Smoke metrics in §7 are integration sanity only, **not paper results**.
