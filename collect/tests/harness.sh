# shellcheck shell=bash
# Test harness for the queue system: everything runs against a throw-away tree with a FAKE runner, a FAKE docker and a
# FAKE ssh. Nothing here can reach the real docker, the real server, a VM or the GPU (CUA22_TEST=1 makes the workers
# refuse to run without a DOCKER override).

ORCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
T=${T:-$(mktemp -d "${TMPDIR:-/tmp}/cua22orch.XXXXXX")}
PASS=0; FAIL=0; FAILED=()

export CUA22_TEST=1
export FAKE_DOCKER_DIR=$T/docker DOCKER=$ORCH/tests/fake_docker.sh
export CUA22_RUNS=$T/runs CUA22_SRV_RUNS=$T/runs CUA22_LOCAL_RUNS=$T/laptop_runs
export CUA22_LOCKDIR=$T/locks CUA22_RUNNER=$ORCH/tests/fake_runner.sh
export CUA22_SSH=$ORCH/tests/fake_ssh.sh CUA22_SRV=fake CUA22_SRV_PREFIX="" CUA22_VMHOST=$T/vmhost
export CUA22_ORCH_SRV=$ORCH CUA22_LEGACY_RE='/no/such/legacy/worker$'
export CUA22_TICK=1 CUA22_HEARTBEAT_EVERY=2 CUA22_SYNC_EVERY=2 CUA22_KILL_GRACE=10 CUA22_CRASH_NAP_UNIT=1
export CUA22_SYNC_MIN_AGE=2 FAKE_TASK_SECS=1 MEMWATCH_LOG=$T/memwatch.log
# fake VM host ("box") for the remote role: a local bash with HOME=$FAKE_BOX_HOME, reached through fake_box_ssh.sh
export FAKE_BOX_HOME=$T/boxhome CUA22_BOX_SSH=$ORCH/tests/fake_box_ssh.sh CUA22_BOX_PREFIX=$T/boxhome/
export CUA22_BOX_RUNNER=$ORCH/tests/fake_runner.sh CUA22_BOX_DOCKER=$ORCH/tests/fake_docker.sh
export CUA22_HOSTS=$T/hosts.conf CUA22_BOX_ADDR=fakebox CUA22_BOX_KEY=$T/nokey CUA22_SKIP_KVM=1
export CUA22_BOX_POLL=1 CUA22_BOX_DOWN_SECS=300
mkdir -p "$T/locks" "$T/runs" "$T/laptop_runs" "$FAKE_DOCKER_DIR/c" "$FAKE_BOX_HOME"
echo "gcp addr=fakebox cap=6 default_vms=4" > "$CUA22_HOSTS"

as_server() { env CUA22_ROLE=server "$@"; }
R()  { env CUA22_ROLE=server bash "$ORCH/$1" "${@:2}"; }     # R worker_remote.sh ...  (the remote role also runs on the server)
as_laptop() { env CUA22_ROLE=laptop "$@"; }
S()  { as_server bash "$ORCH/$1" "${@:2}"; }     # S worker_server.sh ...
L()  { as_laptop bash "$ORCH/$1" "${@:2}"; }

ok()   { PASS=$((PASS + 1)); printf '  ok   %s\n' "$1"; }
bad()  { FAIL=$((FAIL + 1)); FAILED+=("$1"); printf '  FAIL %s\n' "$1"; }
check() { # check "description" cmd...
  local d=$1; shift
  if "$@" >/dev/null 2>&1; then ok "$d"; else bad "$d"; fi
}
eq() { # eq "description" expected actual
  if [ "$2" = "$3" ]; then ok "$1"; else bad "$1 (expected '$2', got '$3')"; fi
}
section() { printf '\n== %s\n' "$*"; }
wait_for() { # wait_for SECS "description" cmd...   (cmd is eval'ed again every 0.3 s; single-quote anything with $(...))
  local secs=$1 d=$2 end; shift 2
  end=$(( $(date +%s) + secs ))
  while [ "$(date +%s)" -lt "$end" ]; do eval "$*" >/dev/null 2>&1 && { ok "$d"; return 0; }; sleep 0.3; done
  bad "$d (timeout ${secs}s)"; return 1
}
quiet_wait() { local secs=$1; shift; local end=$(( $(date +%s) + secs )); while [ "$(date +%s)" -lt "$end" ]; do "$@" >/dev/null 2>&1 && return 0; sleep 0.3; done; return 1; }

make_meta() { # make_meta FILE N  -> chrome/os/gimp tasks t01..tNN
  python3 - "$1" "$2" <<'PY'
import json, sys
n = int(sys.argv[2]); doms = ["chrome", "os", "gimp"]
m = {}
for i in range(1, n + 1):
    m.setdefault(doms[i % 3], []).append(f"t{i:02d}")
json.dump(m, open(sys.argv[1], "w"))
PY
}
good_memwatch() { # healthy: 20 samples
  : > "$MEMWATCH_LOG"; local i
  for i in $(seq 1 20); do echo "10:00:$(printf %02d $i) avail_MB=12000 disk_free_GB=70 si=1 so=0" >> "$MEMWATCH_LOG"; done
}
bad_memwatch() { # memory pressure
  : > "$MEMWATCH_LOG"; local i
  for i in $(seq 1 20); do echo "10:00:$(printf %02d $i) avail_MB=2500 disk_free_GB=70 si=5000 so=100" >> "$MEMWATCH_LOG"; done
}
n_results() { find "$CUA22_RUNS/$1/results" -name result.txt 2>/dev/null | wc -l; }
n_containers() { "$DOCKER" ps -aq "$@" 2>/dev/null | wc -l; }
done_vms() { # done_vms RUN -> "b000:3 b001:4 ..." sorted
  local f; for f in "$CUA22_RUNS/$1"/done/*; do [ -f "$f" ] && printf '%s:%s\n' "$(basename "$f")" "$(grep -o 'vms=[0-9]*' "$f" | head -1 | cut -d= -f2)"; done | sort | tr '\n' ' '
}
state_of() { # state_of FILE KEY
  grep -m1 "^$2=" "$1" 2>/dev/null | cut -d= -f2-
}
summary() {
  printf '\n%d passed, %d failed\n' "$PASS" "$FAIL"
  [ "$FAIL" = 0 ] || { printf 'FAILED:\n'; printf '  - %s\n' "${FAILED[@]}"; return 1; }
}
cleanup_bg() { # kill leftover background jobs of this shell by PID
  local p; for p in $(jobs -p); do kill "$p" 2>/dev/null; done
}
