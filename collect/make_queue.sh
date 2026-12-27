#!/usr/bin/env bash
# make_queue.sh <run_name> <meta_json> <batch_size> [--shuffle SEED|none] [--taper] [--samples K] [--preset P] [--task-config-dir DIR] [--force]
#   meta_json: OSWorld task list {domain: [ids]} (a path on the SERVER when run from the laptop)
#   Creates ~/cua22/runs/<run_name>/{queue,claims,done,results,logs,ctl,workers}, queue/b000.json ... (shuffled with
#   seed 0 by default so every batch mixes domains; --taper makes the last 2 batches' worth of tasks smaller so one
#   machine does not sit on a long tail; --samples K queues K independent samples per task into results/s0..s{K-1}).
set -u
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/common.sh"
[ $# -ge 3 ] || { sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
orch_py make-queue "$@"
