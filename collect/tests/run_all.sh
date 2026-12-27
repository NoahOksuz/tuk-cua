#!/usr/bin/env bash
# Run every test of this tree: queue/worker/drain (bash, fake runner/docker/ssh), trajectory store + converters,
# rollout service, container-label shim. No VMs, no GPU, no real docker, no network.   bash tests/run_all.sh
# Exit status: 0 only if every suite passed (the python suites' output is shortened with tail, but their rc is kept:
# pipefail; before 2026-12-04 the "| tail" swallowed it). Failing suites are listed at the end.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python3}
rc=0; failed=()
suite() { local name=$1; shift; echo "### $name"; if "$@"; then :; else rc=1; failed+=("$name"); fi; }
pyt() { local n=$1; shift; "$PY" -m unittest "$@" 2>&1 | tail -"$n"; }
suite "queue / workers / drain / finalize" bash tests/test_queue.sh
suite "remote role (box over ssh) + reverse tunnel" bash tests/test_remote.sh
suite "rolling claims (worker_remote_v2.sh, feed runner)" bash tests/test_rolling.sh
suite "holo4-27b-api runner (H Models API preset)" bash tests/test_runner_api.sh
suite "trajectory store + SFT converters" pyt 4 discover -s tests/traj -t .
suite "queue bookkeeping (orch.py)" pyt 3 tests.test_orch
suite "rollout service" pyt 4 tests.test_rollout
suite "container label shim" pyt 4 tests.test_sitecustomize
if [ $rc = 0 ]; then echo "### ALL SUITES PASSED"; else echo "### FAILED SUITES: ${failed[*]}"; fi
exit $rc
