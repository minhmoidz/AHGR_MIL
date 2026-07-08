# Camelyon16-UNI Hugging Face Readiness Report

Date: 2026-07-08
Dataset: `kaczmarj/camelyon16-uni`
URL: https://huggingface.co/datasets/kaczmarj/camelyon16-uni

---

## 1. Executive decision

**Decision: conditionally add Camelyon16-UNI as an optional external/sparse-lesion validation dataset, but do not block Day 1.5 or GRACE v1 implementation on it.**

The dataset is highly relevant for GRACE-MIL because Camelyon16 is a sparse-lesion weak-supervision setting where slide-level labels are especially unsafe to broadcast to all patches. It is therefore a strong stress test for the supervised-entropy double-bind hypothesis.

However, the dataset is gated and the current local Hugging Face token is invalid for gated-file downloads. We could inspect the public README and file listing, but could not download sample `.pt` or `.h5` data files yet.

---

## 2. Access status

Visible metadata:

- Dataset ID: `kaczmarj/camelyon16-uni`
- Private: no
- Gated: `auto`
- Current SHA: `4f795b7392aef72bd1098a659cc30d27ab823061`
- License tag: `cc-by-nc-sa-4.0`
- Modality tag: `image`

Local Hugging Face state:

- `huggingface_hub` is installed.
- A token exists locally, but `whoami` reports it is invalid.
- `README.md` was downloadable.
- Gated files such as embeddings and coordinate HDF5 files returned HTTP 401.

Required user action:

```bash
! hf auth login
```

or:

```bash
! huggingface-cli login
```

Then accept access terms on the Hugging Face dataset page if not already accepted.

---

## 3. README-confirmed dataset structure

From the downloaded README:

- Repository contains patch embeddings for CAMELYON16 made with the UNI foundation model.
- Patches are 128 × 128 micrometers.
- Tissue segmentation and patching were done with a modified CLAM toolkit.
- `patches` contains HDF5 files with patch coordinates.
- The `/coords` dataset has an attribute `patch_size`, equivalent to 128 micrometers in pixels.
- `embeddings` contains PyTorch files with embeddings.
- Each CAMELYON16 specimen is stored in a separate embedding file.
- Each embedding file contains a 2D tensor of shape `(n_patches, n_features)`.
- `n_patches` varies across specimens.
- Patch order is identical between the patch HDF5 coordinate file and the feature PyTorch file.

This is exactly the kind of structure needed for WSI MIL and GRACE grouping/audit, assuming `n_features = 1536` for UNI.

---

## 4. File listing audit

A public file listing was available. Audit file generated:

- `CAMELYON16_UNI_HF_FILE_AUDIT.csv`

Counts:

| Top-level | Count |
|---|---:|
| `embeddings/` | 399 |
| `patches/` | 1198 |
| root files | 2 |

Embedding files:

| Prefix | Count | Range | Missing IDs |
|---|---:|---:|---|
| `normal_*.pt` | 159 | 001–160 | 086 missing |
| `tumor_*.pt` | 111 | 001–111 | none observed |
| `test_*.pt` | 129 | 001–130 | 049 missing |

Patch files:

- `patches/patches/*.h5`: coordinate HDF5 files.
- `patches/masks/*.jpg`: mask images.
- `patches/stitches/*.jpg`: stitched overview images.
- `patches/process_list_autogen.csv`: present in file listing.

Expected per-slide pairs:

- `embeddings/<slide_id>.pt`
- `patches/patches/<slide_id>.h5`
- optional `patches/masks/<slide_id>.jpg`
- optional `patches/stitches/<slide_id>.jpg`

---

## 5. Labels and splits

Labels inferred from file names:

- `normal_*` → likely label 0.
- `tumor_*` → likely label 1.
- `test_*` → unlabeled in file names; labels require CAMELYON16 official test reference CSV or a metadata file.

Important caveat:

- The repository file listing does not show an obvious labels CSV for `test_*` slides.
- The file listing contains `patches/process_list_autogen.csv`, but we could not download it because gated files require valid auth.
- The README does not explicitly provide labels/splits.

Recommended protocol options after authentication:

1. **If official test labels are included or can be matched:**
   - Use CAMELYON16 official train/test split.
   - Train on `normal_*` + `tumor_*`; test on `test_*`.

2. **If test labels are not available locally:**
   - Use only `normal_*` + `tumor_*` for internal 5-fold CV.
   - Treat Camelyon16 as sparse-lesion internal validation, not official external test.
   - Do not report test performance on `test_*` without verified labels.

3. **If official train/test labels can be obtained separately from CAMELYON16:**
   - Build a `slide_id,label,split` manifest using official labels.

---

## 6. Suitability for GRACE-MIL

### Strong reasons to include

- Camelyon16 is a sparse-positive WSI task.
- Positive slides can contain very few tumor patches, making patch-level slide-label CE especially noisy.
- The dataset has UNI embeddings, so it aligns with the current feature setting.
- Coordinate HDF5 files are available, enabling group-level audit and heatmaps.
- It provides a non-TCGA benchmark and helps reduce overfitting to TCGA subtype tasks.

### Main risks

- Gated access currently blocks sample inspection.
- Test labels/splits are not confirmed from the visible README.
- Full integration may require a converter from `.pt` + `.h5` to the local project manifest/loader format.
- License is CC-BY-NC-SA-4.0, so it is for non-commercial academic use with attribution and share-alike obligations.

---

## 7. Readiness score

| Criterion | Status |
|---|---|
| Public metadata visible | PASS |
| README accessible | PASS |
| UNI embeddings present | LIKELY PASS, README says UNI embeddings |
| Feature dimension verified | BLOCKED until sample download |
| Coordinates present | LIKELY PASS, README says HDF5 coords |
| Labels verified | PARTIAL: train labels inferable from names; test labels blocked/missing |
| Official split verified | PARTIAL: names imply train/test, but labels for test need verification |
| Sample data downloaded | BLOCKED by gated access |
| Loader smoke test | NOT YET |
| Ready for full experiments | NOT YET |

Overall: **PROMISING / ADD AFTER AUTH + SAMPLE SCHEMA CHECK.**

---

## 8. Next actions after Hugging Face login

Run the following readiness steps:

1. Download small sample:

```python
from huggingface_hub import hf_hub_download
for f in [
    'embeddings/normal_001.pt',
    'embeddings/tumor_001.pt',
    'embeddings/test_001.pt',
    'patches/patches/normal_001.h5',
    'patches/process_list_autogen.csv',
]:
    hf_hub_download('kaczmarj/camelyon16-uni', f, repo_type='dataset', local_dir='data/camelyon16_uni_hf_sample')
```

2. Inspect `.pt` tensor:

```python
import torch
x = torch.load('data/camelyon16_uni_hf_sample/embeddings/normal_001.pt', map_location='cpu')
print(type(x))
print(x.shape if hasattr(x, 'shape') else x.keys())
```

3. Inspect coordinate HDF5:

```python
import h5py
with h5py.File('data/camelyon16_uni_hf_sample/patches/patches/normal_001.h5', 'r') as f:
    print(list(f.keys()))
    print(f['coords'].shape, f['coords'].dtype)
    print(dict(f['coords'].attrs))
```

4. Build manifest if schema passes:

```text
slide_id,label,split,embedding_path,coord_path
normal_001,0,train,...
tumor_001,1,train,...
test_001,TODO_LABEL,test,...
```

5. Decide protocol:

- Official train/test if test labels available.
- Otherwise train-only 5-fold CV using normal/tumor slides.

---

## 9. Recommendation for current timeline

Do **not** delay Day 1.5 split/calibration audit for Camelyon16.

Recommended order:

1. Continue Day 1.5 on current TCGA/RCC/ESCA/Lung results.
2. In parallel, user logs into Hugging Face and accepts dataset terms.
3. Run Camelyon sample schema check.
4. If sample passes, add Camelyon16 as optional Phase 7 external/sparse-lesion validation in the GRACE checklist.
5. If labels/splits are missing or integration is slow, defer Camelyon16 until after GRACE v1 proxy results.

---

## 10. Paper usage if added

Best role in paper:

> Optional sparse-lesion validation for the supervised-entropy double-bind hypothesis.

Potential questions Camelyon16 can answer:

- Does patch-level CE become especially harmful when positive slides contain sparse tumor regions?
- Does group-level reliability improve calibration or selective prediction in sparse lesion detection?
- Do high-reliability/high-entropy groups align with tumor regions or audit-worthy regions?

Do not claim official Camelyon16 test performance unless official labels and protocol are verified.
