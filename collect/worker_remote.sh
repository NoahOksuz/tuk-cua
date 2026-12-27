#!/usr/bin/env bash
# Worker for a VM host ("box", default --host gcp) that is driven FROM THE SERVER over ssh. The box never logs into the
# server: claims, ctl, drain, heartbeats and events stay local; per batch the worker pushes the batch to the box, starts the
# runner there detached (pid files, labels), polls it, pulls finished results back (periodically and at the end) and writes
# done/<b> with machine=<host> and vms=N.
#   worker_remote.sh <run_name> <preset> [vms] [--host gcp] [--daemon] [--once] [--max-batches N] [--no-foreign-guard]
#                    [--no-vllm-check] [--poll SECS] [--dry-run] [-- extra runner args]
# [vms] (default 12, cap 14: ~/.cua22/hosts.conf) is written to runs/<run>/ctl/<host>_vms and re-read at every batch boundary.
# Needs the reverse tunnel (tunnel.sh <host>, 127.0.0.1:18080 on the box -> vLLM) and a prepared box (box_check.sh <host>).
# Drain: drain.sh <run> <host>.  Spot preemption: the claim is released after CUA22_BOX_DOWN_SECS (300) without an answer.
exec bash "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/worker.sh" remote "$@"
