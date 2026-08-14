# BiMamba-topology-verified canonical matrix (Lung + ESCA routing claim)

## Execution target (phased)

P1 (routing claim — **currently launched**):

| Dataset | Mode | Folds | New runs | Runner | Provenance family |
|---------|------|-------|----------|--------|-------------------|
| TCGA-Lung | IER (IER-Patch only) | f0–f4 | 5 | `Meta_Ours/run_ours.py` | `hier` |
| TCGA-Lung | HIER (IER-Patch + AHGR learned routing) | f0–f4 | 5 | `Meta_Ours/run_ours.py` | `hier` |
| TCGA-Lung | hier_identity (w_eff≡1, aux supervision identical) | f0–f4 | 5 | `Meta_Ours/run_ours.py` | `hier` |
| TCGA-ESCA | hier_identity (mirrors existing hier `abl2_nowarmup`) | f0–f4 | 5 | `Meta_Ours/run_ours.py` | `hier` |
| **P1 total** | | | **20** | | |

P2 (deferred until GPU/disk free): hier_random (random entropy routing) — Lung f0–f4 (5) + ESCA f0–f4 (5) = 10.

P3 (deferred): SOTA baselines on canonical Lung — ACMIL f1–f4 (4), DSMIL f1–f4 (4), TransMIL f0–f4 (5) = 15.

`uniform_grace_identity_ctrl` is **NOT part of the routing ablation** (it is a GRACE-group control: it also disables IER+AHGR aux — confounded vs hier). It is removed from P1 and reserved under the GRACE group; not relaunched in this batch.

## Shared constants — Lung

- `$SPLIT_DIR = /home/minhtt/Gmmamba_ours/splits/canonical/TCGA-Lung`
- `$FEAT_DIR = /home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features`
- All P1/P2 runs: `--dataset TCGA-Lung --label_smoothing 0.0 --n_classes 2 --epoch 100 --seed 42`
- Conda env `gmmamba`; `MAMBA_BACKEND=native`; `PYTHONPATH` from `scripts/env.sh`
- All jobs via `scripts/run_with_provenance.sh --model-family hier <out_dir> <cmd...>`

Lung split full SHA-256 / expected test rows:

| Fold | Split file | Full SHA-256 | Test rows |
|------|------------|--------------|-----------|
| 0 | `$SPLIT_DIR/fold_0.csv` | `8f625972551c0cb211bff0cfb3069f73b1a7e3f2e919b1d2d839a6b34e66dc45` | 215 |
| 1 | `$SPLIT_DIR/fold_1.csv` | `bb22cd5ecf6cbc7248f1ff9e100d7646a9ed99296d007c8ab7ace4d247d22020` | 202 |
| 2 | `$SPLIT_DIR/fold_2.csv` | `0052b635cc45cba61c4e80874b546fc064770bcbe546826866b3b0338efc94a8` | 211 |
| 3 | `$SPLIT_DIR/fold_3.csv` | `18958b909ef6efe168734fe046933ee31e1c7a95674c6e618327162e227b6841` | 205 |
| 4 | `$SPLIT_DIR/fold_4.csv` | `f4205a5deeabaf63b5276eee9c7f715cc9e1a66a8c3209636c7fb503d63daef3` | 210 |

## Shared constants — ESCA

- `$ESCA_SPLIT_DIR = /home/minhtt/Gmmamba_ours/splits/TCGA-ESCA`
- `$ESCA_FEAT_DIR = /home/minhtt/Gmmamba_ours/data/TCGA-ESCA/features`
- ESCA main model (hier) already exists: `results/p5_esca/TCGA-ESCA/abl2_nowarmup_fold{0..4}` (IER+AHGR, `--patch_aux_gamma 0.01 --group_aux_gamma 0.01 --aux_warmup_epochs 0 --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3`, LS 0, seed 42). Controls mirror these exact flags and only toggle `--ahgr_identity` / `--use_random_routing`.

ESCA split full SHA-256 / expected test rows:

| Fold | Split file | Full SHA-256 | Test rows |
|------|------------|--------------|-----------|
| 0 | `$ESCA_SPLIT_DIR/fold_0.csv` | `82f396fdfe30f219a57afe33913cb9601858b86bd8f97fe87bdfb9c4a87b79a4` | 31 |
| 1 | `$ESCA_SPLIT_DIR/fold_1.csv` | `9e376b9e787a49be04febe15df60d4b679bc8f30dbcda1baf4a1f4a6e79c86c1` | 32 |
| 2 | `$ESCA_SPLIT_DIR/fold_2.csv` | `7b1f7d1e7599fdda10f65c41762569f6ab245e02f235b08f8064443d4f14e623` | 31 |
| 3 | `$ESCA_SPLIT_DIR/fold_3.csv` | `8ab24bbd4d39be87b9046153e87a41fb93dd182c1093fa4b7c797074b5e9b777` | 31 |
| 4 | `$ESCA_SPLIT_DIR/fold_4.csv` | `09170faa86e2d8728188d0b48bc6d607332947eee6061e6d729e2532909d56b3` | 31 |

## Lung P1 — run 001–005: IER (IER-Patch only)

```bash
python Meta_Ours/run_ours.py --dataset TCGA-Lung --label_smoothing 0.0 --fold N \
  --split_csv $SPLIT_DIR/fold_N.csv --feature_dir $FEAT_DIR \
  --output_dir results/canonical/TCGA-Lung/ier_seed42_foldN \
  --n_classes 2 --epoch 100 --seed 42 \
  --use_ier_patch --patch_aux_gamma 0.1 --aux_warmup_epochs 5
```

| Run | Mode | Fold | Output | Test rows |
|-----|------|------|--------|-----------|
| run-001 | IER | 0 | `results/canonical/TCGA-Lung/ier_seed42_fold0` | 215 |
| run-002 | IER | 1 | `results/canonical/TCGA-Lung/ier_seed42_fold1` | 202 |
| run-003 | IER | 2 | `results/canonical/TCGA-Lung/ier_seed42_fold2` | 211 |
| run-004 | IER | 3 | `results/canonical/TCGA-Lung/ier_seed42_fold3` | 205 |
| run-005 | IER | 4 | `results/canonical/TCGA-Lung/ier_seed42_fold4` | 210 |

## Lung P1 — run 006–010: HIER (IER-Patch + AHGR learned routing)

```bash
python Meta_Ours/run_ours.py --dataset TCGA-Lung --label_smoothing 0.0 --fold N \
  --split_csv $SPLIT_DIR/fold_N.csv --feature_dir $FEAT_DIR \
  --output_dir results/canonical/TCGA-Lung/hier_seed42_foldN \
  --n_classes 2 --epoch 100 --seed 42 \
  --use_ier_patch --use_ahgr --patch_aux_gamma 0.1 --group_aux_gamma 0.1 \
  --aux_warmup_epochs 5
```

| Run | Mode | Fold | Output | Test rows |
|-----|------|------|--------|-----------|
| run-006 | HIER | 0 | `results/canonical/TCGA-Lung/hier_seed42_fold0` | 215 |
| run-007 | HIER | 1 | `results/canonical/TCGA-Lung/hier_seed42_fold1` | 202 |
| run-008 | HIER | 2 | `results/canonical/TCGA-Lung/hier_seed42_fold2` | 211 |
| run-009 | HIER | 3 | `results/canonical/TCGA-Lung/hier_seed42_fold3` | 205 |
| run-010 | HIER | 4 | `results/canonical/TCGA-Lung/hier_seed42_fold4` | 210 |

All prior Lung HIER outputs were quarantined (wrong-backbone / prelaunch partial); all 5 folds are fresh runs.

## Lung P1 — run 011–015: hier_identity (clean routing control)

Applied group weights forced to 1 (`--ahgr_identity`) while φ-head logits/entropy and IER+AHGR aux losses stay byte-identical to HIER; aux still logs the learned `w`.

```bash
python Meta_Ours/run_ours.py --dataset TCGA-Lung --label_smoothing 0.0 --fold N \
  --split_csv $SPLIT_DIR/fold_N.csv --feature_dir $FEAT_DIR \
  --output_dir results/canonical/TCGA-Lung/hier_identity_seed42_foldN \
  --n_classes 2 --epoch 100 --seed 42 \
  --use_ier_patch --use_ahgr --ahgr_identity \
  --patch_aux_gamma 0.1 --group_aux_gamma 0.1 --aux_warmup_epochs 5
```

| Run | Mode | Fold | Output | Test rows |
|-----|------|------|--------|-----------|
| run-011 | hier_identity | 0 | `results/canonical/TCGA-Lung/hier_identity_seed42_fold0` | 215 |
| run-012 | hier_identity | 1 | `results/canonical/TCGA-Lung/hier_identity_seed42_fold1` | 202 |
| run-013 | hier_identity | 2 | `results/canonical/TCGA-Lung/hier_identity_seed42_fold2` | 211 |
| run-014 | hier_identity | 3 | `results/canonical/TCGA-Lung/hier_identity_seed42_fold3` | 205 |
| run-015 | hier_identity | 4 | `results/canonical/TCGA-Lung/hier_identity_seed42_fold4` | 210 |

`--ahgr_identity` verified in `Meta_Ours/models/AHGR_module.py`: forward computes logits/entropy/w as normal; `w_eff = ones_like(w)` when `identity_mode`; `h_prime = w_eff.unsqueeze(-1) * h`; aux returns original learned `weight`. Forward unit test `/tmp/opencode/test_ahgr_identity.py` asserts `h' == h`, aux `weight != 1`, logits/entropy identical under toggle.

## ESCA P1 — hier_identity (mirrors `abl2_nowarmup` = existing hier)

```bash
python Meta_Ours/run_ours.py --dataset TCGA-ESCA --label_smoothing 0.0 --fold N \
  --split_csv $ESCA_SPLIT_DIR/fold_N.csv --feature_dir $ESCA_FEAT_DIR \
  --output_dir results/canonical/TCGA-ESCA/hier_identity_seed42_foldN \
  --n_classes 2 --epoch 100 --seed 42 \
  --use_ier_patch --use_ahgr --ahgr_identity \
  --patch_aux_gamma 0.01 --group_aux_gamma 0.01 \
  --patch_alpha 0.5 --group_alpha 0.5 --group_beta 0.3 --aux_warmup_epochs 0
```

| Run | Mode | Fold | Output | Test rows |
|-----|------|------|--------|-----------|
| run-001 | hier_identity | 0 | `results/canonical/TCGA-ESCA/hier_identity_seed42_fold0` | 31 |
| run-002 | hier_identity | 1 | `results/canonical/TCGA-ESCA/hier_identity_seed42_fold1` | 32 |
| run-003 | hier_identity | 2 | `results/canonical/TCGA-ESCA/hier_identity_seed42_fold2` | 31 |
| run-004 | hier_identity | 3 | `results/canonical/TCGA-ESCA/hier_identity_seed42_fold3` | 31 |
| run-005 | hier_identity | 4 | `results/canonical/TCGA-ESCA/hier_identity_seed42_fold4` | 31 |

## P2 — hier_random (deferred)

Same templates plus `--use_random_routing` (AHGR weights drawn from `rand_like`, otherwise identical aux machinery). Lung f0–f4 + ESCA f0–f4 = 10 runs.

## P3 — SOTA baselines (deferred)

Same canonical Lung split/feature set; ACMIL f1–f4 (`ACMIL/ACMIL/run_esca.py`), DSMIL f1–f4 (`dsmil-wsi/run_esca_uni.py`), TransMIL f0–f4 (`TransMIL/TransMIL/run_esca.py`); `--epoch 100 --seed 42 --label_smoothing 0.0 --num_workers 0`. Legacy completed `ACMIL_seed42_fold0` / `DSMIL_seed42_fold0` retained as retrospective provenance.

## uniform_grace_identity_ctrl — moved to GRACE group (not launched)

`Meta_Ours` config-diff (real parser, same flags as launcher) shows it differs from hier in 7 keys: `grace_control none→uniform`, `grace_routing off→on`, `group_aux_gamma 0.1→0.0`, `patch_aux_gamma 0.1→0.0`, `use_ahgr true→false`, `use_grace false→true`, `use_ier_patch true→false`. It is therefore a GRACE control (identity routing + GRACE regularization, IER+AHGR aux disabled), NOT a routing-vs-hier control. Reserved for a future GRACE ablation; name unchanged.

## Provenance levels

```
┌────────────────────────────────┬───────────────────────────────────────────────┐
│        Artifact group          │                Provenance level                │
├────────────────────────────────┼───────────────────────────────────────────────┤
│ ESCA hier (p5 abl2_nowarmup)   │ Existing config/split/metrics evidence         │
├────────────────────────────────┼───────────────────────────────────────────────┤
│ P1/P2/P3 canonical jobs        │ Prospective: wrapper provenance               │
└────────────────────────────────┴───────────────────────────────────────────────┘
```

- Every canonical job produces `provenance.yaml` (run_id, git SHAs/dirty flags, conda env, python/torch versions, `MAMBA_BACKEND`, `PYTHONPATH`, resolved backbone class, resolved BiMamba module file, mamba_ssm version/file, SHA-256 of `IMM.py` and vendored `bimamba.py`, GPU name, escaped command, model family, end fields, exit status) via `scripts/run_with_provenance.sh`.
- Backbone gate is fail-closed: `--model-family hier` resolves to the vendored BiMamba `IMM.py` whose SHA-256 must equal the committed HEAD (`63c96318f3593f30786138ce6ebbd0b858c95e96c27c760684f67a4c96539746`).
