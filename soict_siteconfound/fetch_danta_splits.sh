#!/usr/bin/env bash
# W7 addition (R22): DANTA-MIL had no fetch script at all (audit_danta_nsclc.py required a
# pre-existing --repo-root the user had to clone by hand, with no commit pinned anywhere in
# code). Pins the exact commit cited in manuscript/paper.tex Sect. 5.2.
set -euo pipefail

PINNED_COMMIT="d3cf44df27937e6581c574337142f3e8e40a82f9"  # full hash, from references.bib's dantarepo entry
REPO_URL="https://github.com/Kinajus/DANTA-MIL"  # from references.bib's dantarepo entry (url field)
destination="${1:-/tmp/soict_danta_mil}"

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
echo "DANTA-MIL pinned at $actual_commit (matches manuscript citation)."

python soict_siteconfound/audit_danta_nsclc.py --repo-root "$destination"
