#!/usr/bin/env bash
# W7 fix (R22): pin to the exact commit cited in manuscript/paper.tex, verify it after checkout
# instead of cloning whatever `main` currently points to.
set -euo pipefail

PINNED_COMMIT="6583cf0b0d902c8cc032308262fa3a3befdc0687"  # must match the commit cited in manuscript/paper.tex Sect. 5.3
REPO_URL="https://github.com/bifold-pathomics/PathoROB.git"
destination="${1:-/tmp/soict_pathorob}"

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
echo "PathoROB pinned at $actual_commit (matches manuscript citation)."

python soict_siteconfound/audit_pathorob_metadata.py \
  --metadata-root "$destination/data/metadata" \
  --repo-root "$destination"
