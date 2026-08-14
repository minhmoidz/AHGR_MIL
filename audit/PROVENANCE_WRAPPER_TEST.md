# Provenance Wrapper Tests — Real Evidence

Wrapper under test: `scripts/run_with_provenance.sh` (rewritten per prelaunch gate).

Interface (documented change):
```
scripts/run_with_provenance.sh [--model-family FAMILY] <out_dir> <command...>
```
- FAMILY `hier` (default): requires resolved backbone == `mamba.mamba_ssm.modules.bimamba.BiMamba`.
- FAMILY `ACMIL|DSMIL|TransMIL`: records `model_backbone: not_applicable_to_bimamba` but the environment must still be proven vendor-BiMamba-capable.
- All binding/torch/mamba_ssm checks run inside the gmmamba env via
  `conda run -n "$CONDA_ENV" env PYTHONPATH=... MAMBA_BACKEND=... python ...`.
- The wrapper does NOT source `scripts/env.sh` itself; it consumes `CONDA_ENV`, `PYTHONPATH`, `MAMBA_BACKEND` from the invoking environment (with `gmmamba`/`native` defaults). This lets the negative test construct a genuinely vendor-hidden environment.

Run date: 2026-08-02.

## Test 1 — Positive HIER-environment test

Command:
```bash
source scripts/env.sh
bash scripts/run_with_provenance.sh audit/_test_positive_wrapper_v2 /bin/bash -lc 'echo hello'
```

Actual stdout:
```
env=gmmamba | PYTHONPATH set | SPLIT_DIR=/home/minhtt/Gmmamba_ours/splits/canonical/TCGA-Lung | FEAT_DIR=/home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features
hello
```

Actual exit status: `0`

`audit/_test_positive_wrapper_v2/train.log`:
```
hello
```

Full copied `audit/_test_positive_wrapper_v2/provenance.yaml`:
```yaml
run_id: "21ca0aeb-7a07-46d2-adb0-f3f7f8b85007"
start_utc: "2026-08-02T07:39:37Z"
host: "naver"
git_root_sha: "3edb5bcbe645239f69add9584bbc43e0b0b71286"
git_root_dirty: true
git_meta_sha: "6779549d2c994fd88d973fbb097cd99d9e0817dd"
git_meta_dirty: true
conda_env: "gmmamba"
python_executable: "/opt/anaconda3/envs/gmmamba/bin/python"
python_version: "Python 3.10.20"
torch_version: "2.4.0+cu121"
MAMBA_BACKEND: "native"
PYTHONPATH: "/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:"
resolved_backbone: "mamba.mamba_ssm.modules.bimamba.BiMamba"
resolved_bimamba_module_file: "/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL/mamba/mamba_ssm/modules/bimamba.py"
mamba_ssm_version: "2.2.2"
vendor_mamba_package_file: "/opt/anaconda3/envs/gmmamba/lib/python3.10/site-packages/mamba_ssm/__init__.py"
sha256_IMM_py: "63c96318f3593f30786138ce6ebbd0b858c95e96c27c760684f67a4c96539746"
sha256_vendored_bimamba_py: "4c39af8c6955d652c33f2ad28e27f4aa04f4bda59a95fdd14553eca1df3cef77"
gpu_name: "NVIDIA GeForce RTX 4090"
command: "/bin/bash -lc echo\ hello"
model_backbone: "mamba.mamba_ssm.modules.bimamba.BiMamba"
resolved_bimamba_environment: "mamba.mamba_ssm.modules.bimamba.BiMamba"
end_utc: "2026-08-02T07:39:54Z"
elapsed_sec: 17
elapsed_hours: 0.0047
exit_status: 0
```

Result: PASS. Binding resolved to the exact vendor class `mamba.mamba_ssm.modules.bimamba.BiMamba`; target executed; end fields appended; exit 0.

## Test 2 — Direct-baseline marker test (explicit --model-family)

Command:
```bash
source scripts/env.sh
bash scripts/run_with_provenance.sh --model-family ACMIL audit/_test_baseline_marker_v2 /bin/bash -lc 'echo baseline_marker_ok'
```

Actual stdout:
```
env=gmmamba | PYTHONPATH set | SPLIT_DIR=/home/minhtt/Gmmamba_ours/splits/canonical/TCGA-Lung | FEAT_DIR=/home/minhtt/Gmmamba_ours/data/TCGA-Lung/all_features
baseline_marker_ok
```

Actual exit status: `0`

`audit/_test_baseline_marker_v2/train.log`:
```
baseline_marker_ok
```

Full copied `audit/_test_baseline_marker_v2/provenance.yaml`:
```yaml
run_id: "7b4f6d38-9580-4ab2-88eb-db21fd778bf4"
start_utc: "2026-08-02T07:40:10Z"
host: "naver"
git_root_sha: "3edb5bcbe645239f69add9584bbc43e0b0b71286"
git_root_dirty: true
git_meta_sha: "6779549d2c994fd88d973fbb097cd99d9e0817dd"
git_meta_dirty: true
conda_env: "gmmamba"
python_executable: "/opt/anaconda3/envs/gmmamba/bin/python"
python_version: "Python 3.10.20"
torch_version: "2.4.0+cu121"
MAMBA_BACKEND: "native"
PYTHONPATH: "/home/minhtt/Gmmamba_ours/GMMamba/GMMamba:/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL:"
resolved_backbone: "mamba.mamba_ssm.modules.bimamba.BiMamba"
resolved_bimamba_module_file: "/home/minhtt/Gmmamba_ours/MambaMIL/MambaMIL/mamba/mamba_ssm/modules/bimamba.py"
mamba_ssm_version: "2.2.2"
vendor_mamba_package_file: "/opt/anaconda3/envs/gmmamba/lib/python3.10/site-packages/mamba_ssm/__init__.py"
sha256_IMM_py: "63c96318f3593f30786138ce6ebbd0b858c95e96c27c760684f67a4c96539746"
sha256_vendored_bimamba_py: "4c39af8c6955d652c33f2ad28e27f4aa04f4bda59a95fdd14553eca1df3cef77"
gpu_name: "NVIDIA GeForce RTX 4090"
command: "/bin/bash -lc echo\ baseline_marker_ok"
model_backbone: "not_applicable_to_bimamba"
resolved_bimamba_environment: "mamba.mamba_ssm.modules.bimamba.BiMamba"
end_utc: "2026-08-02T07:40:27Z"
elapsed_sec: 17
elapsed_hours: 0.0047
exit_status: 0
```

Result: PASS. Explicit `--model-family ACMIL` marker recorded `model_backbone: not_applicable_to_bimamba` while `resolved_bimamba_environment` proves the env is vendor-BiMamba-capable. No fragile `echo hello --model ACMIL` parsing is used.

## Test 3 — Negative fail-closed test (vendor roots not visible)

Constructed an environment with no `scripts/env.sh` sourced and an empty `PYTHONPATH` (so neither vendor root is visible to the gmmamba binding check). `CONDA_ENV`/`MAMBA_BACKEND` default inside the wrapper (gmmamba/native), but the binding check `import models.IMM` cannot find `models`.

Command:
```bash
env -i HOME="$HOME" PATH="$PATH" bash scripts/run_with_provenance.sh audit/_test_negative_wrapper_v2 /bin/bash -lc 'echo SHOULD_NOT_RUN'
```

Actual stdout:
```
[PROVENANCE FATAL] Binding check failed or unresolved. Resolved backbone='UNRESOLVED', expected='mamba.mamba_ssm.modules.bimamba.BiMamba'. Not executing target command.
```

Actual exit status: `3` (non-zero)

Proof the target never ran:
- `echo SHOULD_NOT_RUN` never appears anywhere in output.
- `audit/_test_negative_wrapper_v2/train.log` does not exist:
  ```
  $ ls audit/_test_negative_wrapper_v2/
  provenance.yaml
  ```
  (only `provenance.yaml`, no `train.log`)

`audit/_test_negative_wrapper_v2/provenance.yaml` (failure record):
```yaml
run_id: "2138fa07-9add-4fd2-8ae4-7a764f967256"
start_utc: "2026-08-02T07:40:32Z"
host: "naver"
git_root_sha: "3edb5bcbe645239f69add9584bbc43e0b0b71286"
git_root_dirty: true
git_meta_sha: "6779549d2c994fd88d973fbb097cd99d9e0817dd"
git_meta_dirty: true
conda_env: "gmmamba"
python_executable: "/opt/anaconda3/envs/gmmamba/bin/python"
python_version: "Python 3.10.20"
torch_version: "2.4.0+cu121"
MAMBA_BACKEND: "native"
PYTHONPATH: ""
resolved_backbone: "UNRESOLVED"
resolved_bimamba_module_file: "UNRESOLVED"
mamba_ssm_version: "unknown"
vendor_mamba_package_file: "unknown"
sha256_IMM_py: "63c96318f3593f30786138ce6ebbd0b858c95e96c27c760684f67a4c96539746"
sha256_vendored_bimamba_py: "4c39af8c6955d652c33f2ad28e27f4aa04f4bda59a95fdd14553eca1df3cef77"
gpu_name: "NVIDIA GeForce RTX 4090"
command: "/bin/bash -lc echo\ SHOULD_NOT_RUN"
model_backbone: "unresolved_environment"
resolved_bimamba_environment: "UNRESOLVED"
end_utc: "2026-08-02T07:40:46Z"
elapsed_sec: 14
elapsed_hours: 0.0039
exit_status: 3
```

Result: PASS. Fail-closed: non-zero exit, target `SHOULD_NOT_RUN` never appears, no train.log with target output is created. This is NOT merely `PYTHONPATH=/dev/null`; the wrapper does not re-prepend vendor roots on its own, so an unset `PYTHONPATH` genuinely hides both vendor roots from the binding check.

## Interface-change documentation

The wrapper now takes an explicit `--model-family` flag (before `<out_dir>`), replacing the previous fragile parsing of `--model` from the command string. `scripts/run_canonical_lung.sh` was updated accordingly (see that file). The default family is `hier` (strict BiMamba gate); ACMIL/DSMIL/TransMIL jobs pass `--model-family ACMIL|DSMIL|TransMIL`.
