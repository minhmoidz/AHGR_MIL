#!/usr/bin/env bash
# W7 fix (R22): pin to the exact commit cited in manuscript/paper.tex, verify it after checkout
# instead of cloning whatever `main` currently points to.
set -euo pipefail

PINNED_COMMIT="60fde3a9138b2fb27a163ed6f3e2cf0ef7e8f387"  # must match the commit cited in manuscript/paper.tex Sect. 5.4
REPO_URL="https://huggingface.co/datasets/MahmoodLab/Patho-Bench"
destination="${1:-/tmp/soict_pathobench_hf}"

if [[ ! -d "$destination/.git" ]]; then
  git clone "$REPO_URL" "$destination"
fi
git -C "$destination" fetch origin "$PINNED_COMMIT" || true
git -C "$destination" checkout "$PINNED_COMMIT"

actual_commit="$(git -C "$destination" rev-parse HEAD)"
if [[ "$actual_commit" != "$PINNED_COMMIT" ]]; then
  echo "ERROR: checked out commit $actual_commit does not match pinned $PINNED_COMMIT" >&2
  exit 1
fi
echo "Patho-Bench pinned at $actual_commit (matches manuscript citation)."

python soict_siteconfound/audit_pathobench_readiness.py --repo-root "$destination"
echo "NOTE: this is the pre-revision, allowlist+head(5) audit (R11). The corrected, real" >&2
echo "network-fetch, full-file audit is soict_siteconfound/revision_v3/e52_pathobench_audit.py," >&2
echo "which fetches directly from the Hugging Face API and does not need this script's clone." >&2
