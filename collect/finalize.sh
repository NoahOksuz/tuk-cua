#!/usr/bin/env bash
# finalize.sh <run_name> [--max-retries N] [--batch-size N] [--release-stale SECS] [--dry-run] [--start <preset>]
#   Re-queues every task that has no result.txt as retry batches r<round>_NNN (a task is retried at most
#   --max-retries times, default 2; the rest is reported as GIVING UP). Tasks inside live or still-queued batches are
#   not duplicated. --release-stale SECS first releases claims whose worker has not heart-beaten for SECS (a dead
#   worker): the original batch is then re-run for its unfinished tasks only. --start <preset> afterwards launches
#   this machine's worker in the foreground (server/laptop by role) until the queue is empty.
set -u
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/common.sh"
[ $# -ge 1 ] || { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
RUN=$1; shift
START=""; ARGS=()
while [ $# -gt 0 ]; do case $1 in --start) START=${2:?preset}; shift ;; *) ARGS+=("$1") ;; esac; shift; done
orch_py finalize "$RUN" "${ARGS[@]}"; rc=$?
if [ -n "$START" ] && [ $rc -eq 0 ]; then
  ROLE=$(detect_role)
  exec bash "$ORCH/worker_${ROLE}.sh" "$RUN" "$START"
fi
exit $rc
