# A1b — Chronology of the Mamba backbone paradox

**Date:** 2026-08-02  
**Scope:** read-only source/log/Git/filesystem inspection plus CPU-only `torch.load(..., map_location='cpu', weights_only=True)`. No model class was instantiated, no forward/inference/training executed, and no CUDA was initialized by the inspection.

## Executive conclusion

The apparent contradiction is resolved by **two serialized backbone topologies**:

1. **P5 ESCA checkpoints (all 15: baseline, IER, trained HIER/no-warmup) are true bidirectional Mamba topology.** Their `basedmodel` dictionaries contain backward branch tensors: `A_b_log`, `D_b`, `conv1d_b`, `x_proj_b`, and `dt_proj_b` in both `BiMamba1` and `BiMamba2`.
2. **Current canonical Lung HIER/IER/uniform checkpoints (5 present) are ordinary unidirectional `mamba_ssm.Mamba` topology.** They contain standard `A_log`, `D`, `conv1d`, `x_proj`, `dt_proj` but no backward-branch tensor family.

This is direct checkpoint evidence. It explains how P5 ESCA ran despite the current environment no longer importing `mamba.mamba_ssm`: P5 was trained with a real bidirectional serialized model, consistent with the vendored `mamba.mamba_ssm` implementation. Canonical Lung was trained later with the changed unidirectional topology.

**Decision:** ESCA P5 and a new run launched today do **not** have the same backbone. New runs today would instantiate ordinary `mamba_ssm.modules.mamba_simple.Mamba` through the current dirty `IMM.py`; P5 ESCA uses true bidirectional topology. Therefore **do not combine ESCA P5 with newly trained results in one backbone-matched paper table**. For the requested workload decision, this makes the correct answer **43 runs**, not 28: the 28 canonical-Lung matrix plus **15 ESCA (baseline/IER/trained-HIER × 5)** if a new paper table must use a single frozen current backbone.

This statement is about checkpoint topology and current executable source. It does not claim that the old P5 execution environment can be reconstructed byte-for-byte: no per-run environment lockfile/package freeze was found.

## 1. Safety and audit input

Safe inspection used PyTorch `2.9.1+cu128` with this only checkpoint API:

```python
torch.load(path, map_location='cpu', weights_only=True)
```

No unsafe fallback (`weights_only=False`) was used. There were **245** checkpoint-like files (`*.pth`, `*.pt`, `*.ckpt`) under `results/`:

| Safe-load / signature category | Count | Meaning |
|---|---:|---|
| `BIDIRECTIONAL` | 108 | Tensor keys contain backward Mamba branch families. |
| `UNIDIRECTIONAL` | 5 | Standard Mamba SSM keys but no backward branch. |
| `NO_IDENTIFIABLE_MAMBA` | 63 | E.g., ACMIL/DSMIL non-Mamba models or names not matching the first scanner’s Mamba prefix; not a claim of unidirectional architecture. |
| `SAFE_LOAD_BLOCKED: UnpicklingError` | 69 | Candidate E `.ckpt` files require unsafe/custom deserialization; deliberately not loaded. |

A second recursive tensor-key scan found 108 bidirectional / 5 unidirectional / 63 no-identifiable-Mamba / 69 safe-blocked. No `dwconv` fallback-only checkpoint signature was found among safely inspectable Mamba checkpoints.

### Signature rule

- **True bidirectional:** one or more saved `A_b_log`, `D_b`, `conv1d_b`, `x_proj_b`, or `dt_proj_b` tensor names.
- **Unidirectional:** standard Mamba tensors (`A_log`, `D`, `conv1d`, `x_proj`, `dt_proj`, `in_proj`, `out_proj`) without the backward family.
- **Fallback Conv1d:** fallback-only `dwconv` schema without SSM keys.

These rules are source-grounded. The real vendored BiMamba declares backward tensors at `MambaMIL/MambaMIL/mamba/mamba_ssm/modules/bimamba.py:98,114,119,161-169`; its computation consumes them at `:198-225,244-298`. Its source hash is `4c39af8c6955d652c33f2ad28e27f4aa04f4bda59a95fdd14553eca1df3cef77`.

## 2. Direct checkpoint evidence

### 2.1 P5 ESCA

All 15 files below safely load and have the exact true-bidirectional key family. They are 27,442,850 bytes each and have mtimes on 2026-06-04 12:33–20:03:

```text
results/p5_esca/TCGA-ESCA/baseline_fold{0..4}/best_model.pth
results/p5_esca/TCGA-ESCA/ier_fold{0..4}/best_model.pth
results/p5_esca/TCGA-ESCA/abl2_nowarmup_fold{0..4}/best_model.pth
```

Representative safely read `basedmodel` keys from `results/p5_esca/TCGA-ESCA/abl2_nowarmup_fold0/best_model.pth`:

```text
BiMamba1.0.weight
BiMamba1.0.bias
BiMamba1.1.A_log
BiMamba1.1.A_b_log
BiMamba1.1.D
BiMamba1.1.D_b
BiMamba1.1.in_proj.weight
BiMamba1.1.conv1d.weight
... BiMamba1.1.conv1d_b.*, x_proj_b.*, dt_proj_b.*
... BiMamba2.1.A_b_log, D_b, conv1d_b.*, x_proj_b.*, dt_proj_b.*
```

This is **direct evidence that P5 ESCA serialized true bidirectional Mamba**, not current plain `mamba_ssm.Mamba`, and not the Conv1d fallback.

The P5 launcher intended to make the local vendor package importable:

```bash
export PYTHONPATH="/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:${PYTHONPATH:-}"
```

Source: `Meta_Ours/run_p5_esca.sh:1-4`; it invokes `run_ours.py` for HIER with P5 flags at `:8-15`. The P5 logs also record warnings from the vendored selective-scan source, e.g. `results/p5_esca/TCGA-ESCA/abl2_nowarmup_fold0/train_log.txt:1-7`, corroborating local Mamba package use. That log evidence is supporting; checkpoint signatures are decisive.

### 2.2 Canonical Lung

Every present canonical HIER-family checkpoint safely loads as unidirectional topology:

```text
results/canonical/TCGA-Lung/hier_seed42_fold0/best_model.pth  2026-07-30 10:41
results/canonical/TCGA-Lung/hier_seed42_fold1/best_model.pth  2026-07-31 11:19
results/canonical/TCGA-Lung/hier_seed42_fold2/best_model.pth  2026-07-31 16:22
results/canonical/TCGA-Lung/ier_seed42_fold0/best_model.pth   2026-08-02 03:54
results/canonical/TCGA-Lung/uniform_ctrl_seed42_fold0/best_model.pth 2026-08-02 08:04
```

Each is 26,463,733 bytes. Representative `basedmodel` keys from canonical HIER fold 0:

```text
BiMamba1.0.weight
BiMamba1.0.bias
BiMamba1.1.A_log
BiMamba1.1.D
BiMamba1.1.in_proj.weight
BiMamba1.1.conv1d.weight
BiMamba1.1.conv1d.bias
BiMamba1.1.x_proj.weight
BiMamba1.1.dt_proj.weight
...
```

No `A_b_log`, `D_b`, `conv1d_b`, `x_proj_b`, or `dt_proj_b` key occurs in any of the five. Thus they are **serialized ordinary unidirectional Mamba topology**.

Canonical launcher history is consistent with this split in chronology: `scripts/run_canonical_lung.sh:14` exports the same project/vendor PYTHONPATH, and calls HIER at `:22-31`; however the canonical checkpoint key schema proves the runner observed the current alias behavior at its training time, rather than the true BiMamba source class.

### 2.3 Other historical result groups

- Legacy GMMamba/MambaMIL ESCA and Lung checkpoints inspected under `results/GMMamba/…`, `results/MambaMIL/…`, plus P6 Lung baseline/HIER checkpoints, are bidirectional by the same direct key signature.
- P6 HIER has two bidirectional checkpoint files per run (best and SWA) where present.
- 69 Candidate E `.ckpt` inputs are `UNINSPECTED` because `weights_only=True` refused their serialized globals; no unsafe load was performed.
- ACMIL/DSMIL checkpoint absence of Mamba keys is expected for those architectures and cannot be used to classify them as single-Mamba.

## 3. Why the current code disagrees with historical P5 topology

Current dirty source begins with `mamba_backend = os.environ.get("MAMBA_BACKEND", "native")` at `GMMamba/GMMamba/models/IMM.py:7`. Its native branch aliases all named Mamba variants:

```python
try:
    from mamba_ssm import Mamba
    SRMamba = Mamba
    BiMamba = Mamba
except ImportError:
    BiMamba = SRMambaFallback
    Mamba = SRMambaFallback
    SRMamba = SRMambaFallback
```

Source: `GMMamba/GMMamba/models/IMM.py:43-51` (current file SHA-256 `1df48b885fab08c90fd45902ffee196b0b55a548d590af9e899c253f83399715`). A direct no-model import in A1 resolved all aliases to `mamba_ssm.modules.mamba_simple.Mamba`.

`IMM_block` only instantiates `BiMamba` at `IMM.py:90-97` and `:104-111`, then executes the two blocks at `:131-133` and `:149-151`. Thus current execution uses ordinary Mamba twice, regardless of the `BiMamba` variable name.

At current runtime `mamba_ssm` is installed at `/opt/anaconda3/lib/python3.13/site-packages/mamba_ssm`, package version `2.3.2.post1`; it does not export `SRMamba` or `BiMamba` at package root. Current `mamba.mamba_ssm` import fails, as documented in `audit/A1_backbone.md`.

The committed `HEAD` file instead imports `SRMamba`, `BiMamba`, and `Mamba` from `mamba.mamba_ssm` (`git show HEAD:GMMamba/GMMamba/models/IMM.py`, lines 44–46). That source would fail in the current Python 3.13 environment unless `MambaMIL/MambaMIL` was included on `PYTHONPATH`—which it is in historical P5/canonical launch scripts. The current replacement alias is uncommitted (`git status --porcelain -- GMMamba/GMMamba/models/IMM.py` reports `M`); `git log --follow` records its last commit `65028b8c4def…`, date 2026-07-08 14:03:02+07:00. Git does not timestamp the later uncommitted edit.

## 4. Does a real SRMamba/BiMamba implementation exist?

**YES.** It exists in the repository, but current native alias code does not use it:

| Implementation | Exact path | Source evidence |
|---|---|---|
| Vendored package | `MambaMIL/MambaMIL/mamba/mamba_ssm/` | `__init__.py:3-14` exports Mamba, SRMamba, BiMamba; version is 1.1.2 at line 1. |
| True BiMamba | `MambaMIL/MambaMIL/mamba/mamba_ssm/modules/bimamba.py` | class at `:56`; backward parameters at `:98-169`. |
| True SRMamba | `MambaMIL/MambaMIL/mamba/mamba_ssm/modules/srmamba.py` | class at `:56`; backward convolution/projections at `:87-120`. |
| Candidate A vendor copy | `CandidateA_Rebuild/vendor/ahgr_72a5bbf/mamba/mamba_ssm/` | matching exports/classes; not assumed to have trained the current HIER runs. |

`git rev-list --all --objects` also shows these vendored paths in object history. The repository does **not** contain a project-root `mamba/` package; therefore `mamba.mamba_ssm` needs `MambaMIL/MambaMIL` (or equivalent vendor root) on `PYTHONPATH`. This exactly matches `Meta_Ours/run_p5_esca.sh:2` and `scripts/run_canonical_lung.sh:14`.

Installed environments also contain `/opt/anaconda3/envs/gmmamba/lib/python3.10/site-packages/mamba_ssm`, but the filesystem scan did not identify an installed `mamba` package exporting vendored `SRMamba`/`BiMamba`.

## 5. Decision table

| Question | Answer |
|---|---|
| How many checkpoint backbone signatures? | **At least 3 observable categories** across safe-loadable checkpoints: true `BIDIRECTIONAL` (108), plain `UNIDIRECTIONAL` (5), and no identifiable Mamba keys (63 non-Mamba/ambiguous). 69 more are safely blocked, therefore the global number is a lower bound. |
| Which signature is P5 ESCA? | **BIDIRECTIONAL**, all 15 P5 checkpoint files. |
| Which signature is canonical Lung? | **UNIDIRECTIONAL**, every one of the 5 present canonical HIER/IER/uniform checkpoints. Canonical ACMIL/DSMIL are non-Mamba baseline architectures, not counterexamples. |
| Is a true SRMamba/BiMamba present anywhere? | **YES** — `MambaMIL/MambaMIL/mamba/mamba_ssm/modules/{srmamba,bimamba}.py` and Candidate A vendor copy. |
| What backbone did the 187 old runs use? | **Not one backbone.** Among safely inspectable Mamba-family result checkpoints, legacy/P5/P6 groups are bidirectional and current canonical HIER family is unidirectional. Non-Mamba runs and 69 safely blocked checkpoints remain class-specific `UNKNOWN`; do not claim a single backbone for all 187. |
| What would a run today use? | **Ordinary unidirectional `mamba_ssm.modules.mamba_simple.Mamba`**, because current dirty `IMM.py:43-47` aliases `BiMamba` to it and `IMM_block` instantiates `BiMamba` at `:90-111`. It would only use `SRMambaFallback` if `MAMBA_BACKEND=fallback_conv` or import fails (`IMM.py:38-51`). |
| Do ESCA P5 and newly launched runs share a backbone? | **NO.** P5 checkpoint topology is bidirectional; current source creates unidirectional Mamba. |
| 28 or 43 runs? | **43**, if the future canonical evidence set must have a single current frozen backbone: 28 Lung planned fold-runs + 15 ESCA baseline/IER/trained-HIER reruns. |

## 6. Limitations / UNKNOWN

1. Checkpoint keys prove serialized topology, not the exact Python package wheel, CUDA kernel version, or commit at training time.
2. The `Meta_Ours/models/IMM.py` path is a live symlink to the root `GMMamba/GMMamba/models/IMM.py`, shown by `ls -l` and `readlink -f`; a Meta_Ours commit alone does not freeze the resolved root IMM source.
3. No per-run `provenance.yaml`, `pip freeze`, or source hash was found for P5/canonical artifacts. Therefore exact historical environment identity remains **UNKNOWN**.
4. No fallback Conv1d signature was found in safely inspectable Mamba checkpoints; this does not prove a fallback was never used for a missing/uninspectable artifact.
5. Mtime is only supporting chronology, not a proof of training or code identity.

## Stop condition

A1b is complete. Per instruction, no A2 analysis, disk/GPU work, wrapper creation, cleanup plan, moving, split checksum creation, or source modification has been performed after this report. Await explicit approval before proceeding.
