#!/usr/bin/env bash
# Server worker for the generic shared queue.
#   worker_server.sh <run_name> <preset> [vms] [--daemon] [--once] [--max-batches N] [--no-foreign-guard]
#                    [--no-vllm-check] [--poll SECS] [--dry-run] [-- extra runner args]
# [vms] = starting VM count (default 3). The count then follows the memwatch rule at every batch boundary
# (3<->4); pin it with `ctl.sh <run> server <N>`. Stop gracefully: drain.sh <run> server [--exit].
exec bash "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/worker.sh" server "$@"
