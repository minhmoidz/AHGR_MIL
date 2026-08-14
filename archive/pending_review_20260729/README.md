# Pending Review Quarantine — 2026-07-29

## Status

`PENDING REVIEW / NOT AN ACTIVE ENTRYPOINT / NOT PAPER EVIDENCE`

This bundle contains files moved out of active root/result namespaces during a conservative cleanup. No payload content was deleted or rewritten: each payload item preserves its original relative path and is indexed by `MANIFEST.tsv` and `CHECKSUMS.sha256`.

## Scope

The payload contains only high-confidence generated, stale, legacy, or nonconfirmatory artifacts. The cleanup intentionally excludes active Candidate E v2 output, active terminal logs, canonical Research OS files, data, splits, model repositories, manuscript assets, current scripts, existing archives, and the lower-case `results/candidate_e/` tree because that tree remains referenced.

## Restore an item

1. Find its `original_path`, `archive_path`, and SHA-256 in `MANIFEST.tsv`.
2. Verify its current archive hash against `CHECKSUMS.sha256`.
3. Ensure the original destination does not already exist.
4. Move `archive_path` back to `original_path`, preserving the original relative path.

For a directory, restore the directory root in `payload/` rather than restoring individual files. Do not use this bundle as paper evidence or as an executable entrypoint without a separate provenance/governance review.

## Pre-change record

`prechange_state/` captures root and nested-repository Git state, diffs, candidate inventory, active process snapshot, and protected-path metadata fingerprints before relocation. The protected-path fingerprints are metadata-tree hashes: they avoid reading the 96 GB feature corpus while still detecting a path or metadata mutation during this cleanup.
