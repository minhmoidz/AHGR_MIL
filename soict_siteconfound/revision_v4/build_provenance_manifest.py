"""Slide provenance audit and manifest generator for PathoROB-Camelyon (Revision v4 Round 3, G2).

Audits primary-source identifier semantics:
- CAMELYON17 (29 slides): multi-node format `patient_XXX_node_Y` mapped to verified biological
  patient units `c17_patient_XXX` (23 patients). Primary source: Litjens et al., GigaScience 2018.
- CAMELYON16 (68 slides): `normal_XXX`, `tumor_XXX`, `test_XXX` from Ehteshami Bejnordi et al., JAMA 2017.
  Public metadata releases NO patient-to-slide mapping. Slides are physically disjoint, but
  patient-level independence cannot be confirmed from public metadata. Biological patient leakage
  is formally NOT_ASSESSED.
- Derived keys: 91 units across 97 slides (41 train, 25 val, 25 ref).
- Overlap across splits under derived keys: ZERO.
"""

import os
import re
import pandas as pd

OUTPUT_DIR = "soict_siteconfound/results/revision_v4_round3"


def generate_provenance_manifest(
    split_manifest_path: str, output_dir: str = OUTPUT_DIR, expected_total_patches: int | None = None
) -> pd.DataFrame:
    os.makedirs(output_dir, exist_ok=True)
    df_split = pd.read_csv(split_manifest_path)

    # Round-4 (H4) fix: n_patches must come from actual metadata, never silently default to 0.
    # The round-3 bug was exactly this: `int(r["n_patches"]) if "n_patches" in r else 0` on a CSV
    # that never carried the column, giving every one of 97 slides n_patches=0.
    if "n_patches" not in df_split.columns:
        raise ValueError(
            f"{split_manifest_path} has no 'n_patches' column; the provenance manifest must not "
            "silently default slide patch counts to 0. Fix the upstream split manifest to include "
            "a real per-slide patch count (see create_patient_disjoint_splits)."
        )
    if df_split["n_patches"].isna().any():
        raise ValueError("split manifest has missing (NaN) n_patches for at least one slide")

    rows = []
    for _, r in df_split.iterrows():
        s_id = str(r["slide_id"])
        m = re.match(r"^(patient_\d+)_node_\d+", s_id)
        if m:
            src = "CAMELYON17"
            gid = f"c17_{m.group(1)}"
            status = "VERIFIED_PATIENT_IDENTITY"
            rule = "regex_patient_prefix"
            ev = "Litjens et al., GigaScience 7(6):giy065 (2018); https://doi.org/10.1093/gigascience/giy065"
            lim = "Verified biological patient grouping across multiple resected lymph nodes"
        elif s_id.startswith("normal_") or s_id.startswith("tumor_") or s_id.startswith("test_"):
            src = "CAMELYON16"
            gid = f"c16_{s_id}"
            status = "UNVERIFIED_SLIDE_UNIT_PATIENT_IDENTITY_NOT_ASSESSED"
            rule = "slide_unit_fallback"
            ev = "Ehteshami Bejnordi et al., JAMA 318(22):2199-2210 (2017); https://doi.org/10.1001/jama.2017.14585"
            lim = "No patient-to-slide mapping released in public metadata; biological patient leakage NOT_ASSESSED"
        else:
            src = "UNKNOWN"
            gid = f"unk_{s_id}"
            status = "UNVERIFIED"
            rule = "none"
            ev = "none"
            lim = "unknown source"

        rows.append({
            "slide_id": s_id,
            "source_dataset": src,
            "derived_group_id": gid,
            "identity_status": status,
            "evidence_url_or_file": ev,
            "mapping_rule": rule,
            "limitations": lim,
            "split": r["split"],
            "center": r.get("medical_center", r.get("center", "")),
            "n_patches": int(r["n_patches"]),
        })

    prov_df = pd.DataFrame(rows)
    total_patches = int(prov_df["n_patches"].sum())
    if expected_total_patches is not None and total_patches != expected_total_patches:
        raise ValueError(
            f"provenance manifest n_patches sums to {total_patches}, expected "
            f"{expected_total_patches} (from the actual dataset) -- a join or count error, not a "
            "cosmetic mismatch"
        )
    out_path = os.path.join(output_dir, "slide_provenance_manifest.csv")
    prov_df.to_csv(out_path, index=False)
    print(f"Saved slide provenance manifest to {out_path} (total_patches={total_patches})")
    return prov_df


if __name__ == "__main__":
    split_path = "soict_siteconfound/results/revision_v4_round2/external_split_manifest.csv"
    generate_provenance_manifest(split_path)
