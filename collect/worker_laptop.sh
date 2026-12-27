#!/usr/bin/env bash
# Laptop worker for the generic shared queue (claims over SSH, runs locally, rsyncs results back).
#   worker_laptop.sh <run_name> <preset> [vms] [--daemon] [--once] [--max-batches N] [--no-foreign-guard]
#                    [--no-vllm-check] [--poll SECS] [--dry-run] [-- extra runner args]
# Needs the SSH tunnel 127.0.0.1:18080 -> server vLLM. [vms] (default 5, max 5) is written to
# runs/<run>/ctl/laptop_vms on the server and re-read at every batch boundary:
#   scale down gently:  ctl.sh <run> laptop 3        scale down NOW / free the laptop:  drain.sh <run> laptop
exec bash "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/worker.sh" laptop "$@"
