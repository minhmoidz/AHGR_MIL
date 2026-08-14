#!/usr/bin/env bash
set -Eeuo pipefail
cd /home/minhtt/Gmmamba_ours

if [ -z "${LOG_DIR:-}" ]; then
  echo "LOG_DIR not set"
  exit 1
fi

printf 'started_at=%s\n' "$(date -u +%FT%TZ)" | tee "$LOG_DIR/metadata.txt"
printf 'cwd=%s\n' "$PWD" | tee -a "$LOG_DIR/metadata.txt"
printf 'command=pytest CandidateA_Rebuild/tests/test_candidate_a_rebuild_contract.py\n' | tee -a "$LOG_DIR/metadata.txt"

set +e
pytest CandidateA_Rebuild/tests/test_candidate_a_rebuild_contract.py -v 2>&1 | tee "$LOG_DIR/terminal.log"
status=${PIPESTATUS[0]}
set -e

printf 'finished_at=%s\nexit_code=%s\n' "$(date -u +%FT%TZ)" "$status" | tee -a "$LOG_DIR/metadata.txt"
printf 'Task finished. Review %s before closing this tmux session.\n' "$LOG_DIR"
exec bash
