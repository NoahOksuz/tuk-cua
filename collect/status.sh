#!/usr/bin/env bash
# status.sh <run_name> [--domains] [--json] [--recent N] [--watch SECS]
#   progress, mean score, per-machine worker state / VMs / tasks-per-hour, batch table, ETA. Read-only; also works on
#   the legacy EvoCUA run (evocua8b_osw50). From the laptop it asks the server.
set -u
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/common.sh"
[ $# -ge 1 ] || { sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
RUN=$1; shift
WATCH=""; ARGS=()
while [ $# -gt 0 ]; do case $1 in --watch) WATCH=$2; shift ;; *) ARGS+=("$1") ;; esac; shift; done
if [ -n "$WATCH" ]; then
  while :; do clear; date; orch_py status "$RUN" "${ARGS[@]}"; sleep "$WATCH"; done
else
  orch_py status "$RUN" "${ARGS[@]}"
fi
