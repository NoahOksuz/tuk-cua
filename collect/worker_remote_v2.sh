#!/usr/bin/env bash
# Rolling-claims worker for a VM host ("box") driven FROM THE SERVER over ssh (2026-12-05). Same arguments, queue,
# claims, ctl, drain, done/ and state files as worker_remote.sh, but the box is kept at its ctl VM count continuously:
# a VM slot that frees up near the end of a batch goes to the next batch (claimed early) instead of idling until the
# batch's slowest task ends. See lib/worker_rolling.sh (header) and README "1d".
#   worker_remote_v2.sh <run_name> <preset> [vms] [--host gcp] [--daemon] [--once] [--max-batches N] [--no-foreign-guard]
#                       [--no-vllm-check] [--poll SECS] [--dry-run] [--no-rolling] [--max-active N] [--max-runners N]
#                       [-- extra runner args]
# Rollback for a machine: `ctl.sh <run> <machine> exit` (the active batches finish), then start worker_remote.sh again.
exec bash "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/worker_rolling.sh" "$@"
