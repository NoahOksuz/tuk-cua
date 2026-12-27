# shellcheck shell=bash
# Shared functions for the cua22 queue workers, drain.sh, ctl.sh (sourced, never executed).
#
# Process safety rules used everywhere in here:
#   * processes are only ever identified by PID (+ /proc start time, so a recycled PID is never signalled);
#   * descendants come from a `ps -eo pid=,ppid=` snapshot (no command line is ever matched);
#   * containers are only ever identified by the labels our sitecustomize shim puts on them
#     (cua22.managed=1, cua22.run, cua22.machine, cua22.worker, cua22.batch) -- never by image or name.

ORCH_LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORCH="$(cd "$ORCH_LIB/.." && pwd)"

# ----------------------------------------------------------------------------------------- logging
log()  { printf '[%s] %s\n' "$(date +%T)" "$*"; }
warn() { printf '[%s] WARN: %s\n' "$(date +%T)" "$*" >&2; }
die()  { local rc=${2:-1}; printf '[%s] ERROR: %s\n' "$(date +%T)" "$1" >&2; exit "$rc"; }
epoch() { date +%s; }
now_ts() { date +%F_%T; }

# ----------------------------------------------------------------------------------------- processes
# state of a pid: prints one letter (R/S/D/T/Z/...) or nothing if the pid does not exist
proc_state() {
  local s; s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  s=${s##*) }
  printf '%s' "${s%% *}"
}
# start time of a pid in clock ticks since boot (field 22 of /proc/PID/stat; comm may contain spaces/parens)
proc_start() {
  local s; s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  s=${s##*) }
  # shellcheck disable=SC2086
  set -- $s
  printf '%s' "${20}"
}
# is_alive PID [START]: running (not zombie) and, when START is given, still the same process
is_alive() {
  local st; st=$(proc_state "$1") || return 1
  case $st in Z|X) return 1 ;; esac
  if [ -n "${2:-}" ]; then [ "$(proc_start "$1")" = "$2" ] || return 1; fi
  return 0
}
# all descendants of PID (children, grandchildren, ...), one per line, from a ps snapshot
descendants() {
  ps -eo pid=,ppid= 2>/dev/null | awk -v root="$1" '
    { kids[$2] = kids[$2] " " $1 }
    END {
      n = split(kids[root], q, " "); head = 1
      while (head <= n) { c = q[head++]; print c; m = split(kids[c], k2, " "); for (i = 1; i <= m; i++) q[++n] = k2[i] }
    }'
}
# kill_tree PID [START] [GRACE_SECS]: SIGTERM the root (the OSWorld runner handles it: it terminates its env
# processes, which close their containers), wait, then SIGKILL whatever of the snapshot is still the same
# process. Never matches on command lines.
kill_tree() {
  local root=$1 start=${2:-} grace=${3:-60} p snap=() s i
  if [ -n "$start" ] && ! is_alive "$root" "$start"; then
    log "kill_tree: pid $root already gone (or pid reused) -- nothing to kill"; return 0
  fi
  is_alive "$root" || { log "kill_tree: pid $root already gone"; return 0; }
  for p in "$root" $(descendants "$root"); do
    s=$(proc_start "$p") && snap+=("$p:$s")
  done
  log "kill_tree: SIGTERM pid $root (+$(( ${#snap[@]} - 1 )) descendants)"
  kill -TERM "$root" 2>/dev/null
  for ((i = 0; i < grace; i++)); do
    local any=0 e
    for e in "${snap[@]}"; do is_alive "${e%%:*}" "${e##*:}" && { any=1; break; }; done
    [ "$any" = 0 ] && return 0
    sleep 1
  done
  for e in "${snap[@]}"; do
    if is_alive "${e%%:*}" "${e##*:}"; then
      log "kill_tree: SIGKILL pid ${e%%:*}"; kill -KILL "${e%%:*}" 2>/dev/null
    fi
  done
  sleep 1
  return 0
}

# interruptible sleep (a trapped signal in the main shell wakes `wait` immediately)
nap() { sleep "$1" & wait $! 2>/dev/null; }

# ----------------------------------------------------------------------------------------- paths / transport
# setup_paths ROLE RUN: sets MACHINE QR LR LOCAL_RES DOCKER CAP VLLM_URL RUNNER SSH_CMD ... for this machine.
#   QR = run dir on the queue host (the server), LR = run dir on THIS machine (== QR on the server).
setup_paths() {
  ROLE=$1; RUN=$2
  DOCKER=${DOCKER:-docker}
  RMODE=local                       # local: runner is a child of this shell; ssh: runner lives on a box (role remote)
  case $ROLE in
    server)
      MACHINE=${CUA22_MACHINE:-server}
      QUEUE_RUNS=${CUA22_RUNS:-$HOME/cua22/runs}
      LOCAL_RUNS=$QUEUE_RUNS
      CAP=${CUA22_VM_CAP:-4}
      VLLM_URL=${CUA22_VLLM_URL:-http://127.0.0.1:18082/v1}   # teacher port (8080 until 2026-12-04: OSWorld port range)
      RUNNER=${CUA22_RUNNER:-$HOME/cua22/runs/run_cua22_agent.sh}
      REMOTE=0
      ;;
    laptop)
      MACHINE=${CUA22_MACHINE:-laptop}
      SRV=${CUA22_SRV:-user@server.example}
      QUEUE_RUNS=${CUA22_SRV_RUNS:-/path/to/cua22/runs}
      VMHOST=${CUA22_VMHOST:-/path/to/cua22-local/vmhost}
      LOCAL_RUNS=${CUA22_LOCAL_RUNS:-$VMHOST/runs}
      CAP=${CUA22_VM_CAP:-5}
      VLLM_URL=${CUA22_VLLM_URL:-http://127.0.0.1:18080/v1}
      RUNNER=${CUA22_RUNNER:-$VMHOST/cua22_scripts/run_cua22_agent.sh}
      REMOTE=1
      export SSH_AUTH_SOCK=${SSH_AUTH_SOCK:-/tmp/owod-ssh-agent.sock}
      SSH_BIN=${CUA22_SSH:-ssh}
      SSH_CMD=("$SSH_BIN" -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=4)
      SRV_PREFIX=${CUA22_SRV_PREFIX-$SRV:}          # rsync remote prefix; tests set it to "" (local copy)
      RSYNC_E="${SSH_BIN} -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30"
      ;;
    remote)   # worker on the SERVER, runner + containers on a VM host reached over ssh (the box never logs in here)
      BOX_NAME=${CUA22_BOX_NAME:-${CUA22_MACHINE:-gcp}}
      MACHINE=$BOX_NAME
      QUEUE_RUNS=${CUA22_RUNS:-$HOME/cua22/runs}
      LOCAL_RUNS=$QUEUE_RUNS
      REMOTE=0; RMODE=ssh
      BH='$HOME'                    # literal: expanded by the shell on the box
      load_host || die "host '$BOX_NAME' is not configured"
      CAP=${CUA22_VM_CAP:-$BOX_CAP}
      # as seen from the box: reverse tunnel by default; a box that serves its own model (box2) sets vllm= in hosts.conf
      VLLM_URL=${CUA22_BOX_VLLM_URL:-${BOX_VLLM_URL:-http://127.0.0.1:18080/v1}}
      BOX_DOCKER=${CUA22_BOX_DOCKER:-docker}
      BOX_RUNNER=${CUA22_BOX_RUNNER:-$BH/$BOX_VMHOST_REL/cua22_scripts/run_cua22_agent.sh}
      RUNNER=$BOX_RUNNER
      export CUA22_BOX_NAME=$BOX_NAME BOX_DOCKER CUA22_RUN_FOR_HOST=$RUN
      DOCKER=$ORCH_LIB/remote_docker.sh                             # every docker call goes to the box
      if [ "${CUA22_TEST:-}" = 1 ] && { [ -z "${CUA22_BOX_SSH:-}" ] || [ "$BOX_DOCKER" = docker ]; }; then
        die "CUA22_TEST=1 but CUA22_BOX_SSH / CUA22_BOX_DOCKER are not overridden; refusing to reach a real box"
      fi
      ;;
    *) die "unknown role '$ROLE' (set CUA22_ROLE=server|laptop|remote)" ;;
  esac
  QR=$QUEUE_RUNS/$RUN
  LR=$LOCAL_RUNS/$RUN
  LOCAL_RES=$LR/results
  STATE_FILE=$LR/worker_${MACHINE}.state
  LABEL_BASE="cua22.managed=1,cua22.run=$RUN,cua22.machine=$MACHINE"
  PYSITE=$ORCH_LIB/pysite
}

detect_role() {
  if [ -n "${CUA22_ROLE:-}" ]; then printf '%s' "$CUA22_ROLE"; return; fi
  if [ -x "$HOME/cua22/envs/osworld/bin/python" ] && [ -d "$HOME/cua22/OSWorld" ]; then printf server
  elif [ -d /path/to/cua22-local/vmhost/OSWorld ]; then printf laptop
  else printf unknown; fi
}

# T_exec "<bash script>": run a script on the queue host, stdout/stderr passed through, exit status of the script.
T_exec() {
  if [ "$REMOTE" = 1 ]; then
    printf '%s\n' "$1" | timeout "${T_TIMEOUT:-120}" "${SSH_CMD[@]}" "$SRV" bash -s
  else
    bash -c "$1"
  fi
}
# T_retry N "<script>": retry transient failures (laptop: ssh drops)
T_retry() {
  local n=$1 i out rc; shift
  for ((i = 1; i <= n; i++)); do
    out=$(T_exec "$1") && { printf '%s' "$out"; return 0; }
    rc=$?
    warn "queue-host command failed (rc=$rc, attempt $i/$n)"; sleep $((i * 5 > 60 ? 60 : i * 5))
  done
  return 1
}

# ----------------------------------------------------------------------------------------- queue operations
q_unclaimed() {  # prints unclaimed batch names (sorted); non-zero exit = could not ask
  T_exec "cd '$QR' 2>/dev/null || exit 3
for f in queue/*.json; do [ -e \"\$f\" ] || continue; b=\${f#queue/}; b=\${b%.json}
  case \$b in *.opts) continue;; esac
  [ -e \"claims/\$b\" ] || echo \"\$b\"; done"
}
q_claim() {  # q_claim BATCH OWNER_LINE -> 0 if we got it
  local out
  out=$(T_exec "cd '$QR' && mkdir 'claims/$1' 2>/dev/null && printf '%s\n' '$2' > 'claims/$1/owner' && touch 'claims/$1/heartbeat' && echo CLAIMED") || return 1
  [ "$out" = CLAIMED ]
}
q_release() {  # release a claim (and any done mark) so another worker can take the batch
  T_retry 5 "cd '$QR' && rm -f 'claims/$1/owner' 'claims/$1/heartbeat' 'done/$1' && rmdir 'claims/$1' 2>/dev/null; true"
}
q_done() {  # q_done BATCH LINE
  T_exec "cd '$QR' && mkdir -p done && printf '%s\n' '$2' > 'done/$1.tmp' && mv 'done/$1.tmp' 'done/$1'"
}
q_event() {
  T_exec "printf '%s\n' '$(now_ts) $MACHINE $*' >> '$QR/events.log'" >/dev/null 2>&1 || true
}
q_fetch() {  # q_fetch relative/path local_file
  T_exec "cat '$QR/$1'" > "$2"
}

# ctl: CTL[<name>]=<value>, refreshed from <run>/ctl/*
declare -gA CTL=()
ctl_dump_script() {
  printf '%s' "for f in '$QR'/ctl/*; do [ -f \"\$f\" ] && printf 'CTL %s=%s\n' \"\$(basename \"\$f\")\" \"\$(head -c 200 \"\$f\" | tr '\n' ' ')\"; done; true"
}
ctl_parse() {  # stdin: lines "CTL k=v"
  local line k v
  CTL=()
  while IFS= read -r line; do
    case $line in CTL\ *) line=${line#CTL }; k=${line%%=*}; v=${line#*=}; v=${v%% }; CTL["$k"]=$v ;; esac
  done
}
ctl_read() {
  local out
  out=$(T_exec "$(ctl_dump_script)") || return 1
  ctl_parse <<<"$out"
}
ctl_set() {  # ctl_set NAME VALUE  (queue host copy; falls back to a local override file)
  mkdir -p "$LR/ctl"; printf '%s\n' "$2" > "$LR/ctl/$1"
  T_exec "mkdir -p '$QR/ctl' && printf '%s\n' '$2' > '$QR/ctl/$1'" || {
    warn "could not write ctl/$1 on the queue host (kept local copy $LR/ctl/$1)"; return 1; }
}

# ----------------------------------------------------------------------------------------- containers
docker_ok() { timeout 30 "$DOCKER" ps -q >/dev/null 2>&1; }
# containers carrying all labels of a comma separated list (running or not), one id per line
containers_with() {
  local args=() l
  local -a L
  IFS=',' read -ra L <<<"$1"
  for l in "${L[@]}"; do args+=(--filter "label=$l"); done
  timeout 60 "$DOCKER" ps -aq "${args[@]}" 2>/dev/null
}
# remove_labeled LABELS: force-remove every container with those labels; returns how many were removed
remove_labeled() {
  local ids n=0 try
  for try in 1 2 3; do
    ids=$(containers_with "$1" | tr '\n' ' ')
    [ -z "${ids// /}" ] && break
    # shellcheck disable=SC2086
    timeout 120 "$DOCKER" rm -f -v $ids >/dev/null 2>&1
    n=$(( n + $(wc -w <<<"$ids") ))
    sleep 1
  done
  ids=$(containers_with "$1" | tr '\n' ' ')
  [ -n "${ids// /}" ] && warn "containers still present after removal attempts: $ids"
  REMOVED=$n
  return 0
}
# foreign OSWorld containers on this machine (not ours): "count"
count_foreign() {
  local all mine
  all=$(timeout 30 "$DOCKER" ps -q --filter "ancestor=happysixd/osworld-docker" 2>/dev/null | sort)
  mine=$(timeout 30 "$DOCKER" ps -q --filter "label=cua22.managed=1" 2>/dev/null | sort)
  comm -23 <(printf '%s\n' "$all" | sed '/^$/d') <(printf '%s\n' "$mine" | sed '/^$/d') | wc -l
}
# legacy (pre-orchestrate) worker processes still alive on this machine: prints pids. Read-only ps listing.
legacy_workers() {   # matches argv[1]=bash argv[2]=<script> of the old scripts; never our own orchestrate/ scripts
  ps -eo pid=,args= 2>/dev/null | awk -v re="${CUA22_LEGACY_RE:-(^|/)(worker_server_dyn|worker_server|worker_laptop|laptop_switch5)[.]sh$}" '
    $2 ~ /(^|\/)bash$/ && $3 ~ re && $3 !~ /orchestrate/ { print $1 }'
}

# ----------------------------------------------------------------------------------------- remote role: a box driven over ssh
# The worker stays on the server (claims, ctl, drain, heartbeats, events are all local files). On the box live only the
# runner, its containers and a per-batch state dir  ~/<vmhost>/runs/<run>/rstate/<machine>.<batch>/  holding
#   cfg.sh (what to run)  wrapper.pid  runner.pid ("pid starttime")  rc (exit code, written last)  runner.log  todo.json
# The runner is started detached (setsid nohup remote_run.sh): an ssh disconnect/SIGHUP cannot kill it, and it is stopped
# by PID file (remote_ctl.sh stop) + removal of containers by label, never by pattern.
load_host() {  # (re)read the host config: env > ~/.cua22/hosts.conf > built-in default for gcp
  local name=${BOX_NAME:-gcp} conf line tok k v
  BOX_USER=user; BOX_ADDR=""; BOX_KEY=$HOME/.ssh/cua22_$name; BOX_CAP=14; BOX_DEFAULT_VMS=12; BOX_VMHOST_REL=cua22/vmhost; BOX_VLLM_URL=""
  [ "$name" = gcp ] && BOX_ADDR=203.0.113.10  # Spot box: external IP changes on restart; hosts.conf wins
  conf=${CUA22_HOSTS:-$HOME/.cua22/hosts.conf}
  if [ -f "$conf" ]; then
    line=$(grep -m1 -E "^${name}[[:space:]]" "$conf" 2>/dev/null)
    for tok in ${line#"$name"}; do
      k=${tok%%=*}; v=${tok#*=}
      case $k in addr) BOX_ADDR=$v ;; user) BOX_USER=$v ;; key) BOX_KEY=${v/#\~/$HOME} ;; cap) BOX_CAP=$v ;;
        default_vms) BOX_DEFAULT_VMS=$v ;; vmhost) BOX_VMHOST_REL=$v ;; vllm) BOX_VLLM_URL=$v ;; esac
    done
  fi
  BOX_ADDR=${CUA22_BOX_ADDR:-$BOX_ADDR}; BOX_USER=${CUA22_BOX_USER:-$BOX_USER}; BOX_KEY=${CUA22_BOX_KEY:-$BOX_KEY}
  [ -n "$BOX_ADDR" ] || { warn "no address for host '$name' (add '$name addr=<ip>' to $conf)"; return 1; }
  BOX_DOCKER=${CUA22_BOX_DOCKER:-docker}
  BOX_ORCH_REL=$BOX_VMHOST_REL/orchestrate
  BOX_RUN_REL=$BOX_VMHOST_REL/runs/${RUN:-${CUA22_RUN_FOR_HOST:-_}}
  BH='$HOME'
  mkdir -p "$HOME/.cua22" 2>/dev/null
  BSSH=("${CUA22_BOX_SSH:-ssh}" -i "$BOX_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10
        -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new
        -o ControlMaster=auto -o "ControlPath=$HOME/.cua22/cm-%C" -o ControlPersist=60)
  BSSH_NOMUX=("${CUA22_BOX_SSH:-ssh}" -i "$BOX_KEY" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=10
        -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new
        -o ControlMaster=no -o ControlPath=none)         # long-lived connections (the tunnel) must not become a mux master
  BSSH_STR="${BSSH[*]}"
  BOX_PREFIX=${CUA22_BOX_PREFIX-$BOX_USER@$BOX_ADDR:}      # rsync prefix; tests set it to a local directory
  return 0
}
# H_exec "<bash script>": run a script on the box (stdin of `bash -s`); exit status of the script, 255/124 = unreachable
H_exec() {
  load_host || return 255
  printf '%s\n' "$1" | timeout "${H_TIMEOUT:-90}" "${BSSH[@]}" "$BOX_USER@$BOX_ADDR" bash -s
}
H_ping() { H_TIMEOUT=25 H_exec "true" >/dev/null 2>&1; }
# box_ctl SUBCMD ARGS...: remote_ctl.sh on the box (paths are relative to the box's $HOME)
box_ctl() {
  load_host || return 255
  H_exec "bash \"$BH/$BOX_ORCH_REL/lib/remote_ctl.sh\" $(printf '%q ' "$@")"
}
# box_probe: key=value health lines, non-zero when the box does not answer
box_probe() {
  H_TIMEOUT=45 H_exec "echo ssh=ok
if [ -n \"\${CUA22_SKIP_KVM:-}\" ] || { [ -c /dev/kvm ] && [ -w /dev/kvm ]; }; then echo kvm=ok; else echo kvm=fail; fi
if timeout 25 $BOX_DOCKER ps -q >/dev/null 2>&1; then echo docker=ok; else echo docker=fail; fi
echo disk_gb=\$(df -BG --output=avail \"\$HOME\" | tail -1 | tr -d ' G')
if [ -f \"$BH/$BOX_ORCH_REL/lib/remote_ctl.sh\" ]; then echo orch=ok; else echo orch=missing; fi
if command -v rsync >/dev/null 2>&1; then echo rsync=ok; else echo rsync=fail; fi"
}
box_sync_tasks() {  # box_sync_tasks DIR: copy a task-config tree (examples/<domain>/<id>.json ...) to the run's taskcfg/ on the box
  local dir=${1%/}
  load_host || return 1
  [ -d "$dir" ] || { warn "task config dir '$dir' does not exist on this host"; return 1; }
  H_exec "mkdir -p \"$BH/$BOX_RUN_REL/taskcfg\"" >/dev/null || return 1
  timeout 600 rsync -a --delete --timeout=120 -e "$BSSH_STR" "$dir/" "${BOX_PREFIX}$BOX_RUN_REL/taskcfg/" >/dev/null
}
box_sync_code() {  # our lib/ (remote_*.sh, common.sh, pysite/) onto the box, so both sides run the same version
  load_host || return 1
  H_exec "mkdir -p \"$BH/$BOX_ORCH_REL/lib\"" >/dev/null || return 1
  timeout 120 rsync -a --timeout=60 --exclude __pycache__ -e "$BSSH_STR" "$ORCH_LIB/" "${BOX_PREFIX}$BOX_ORCH_REL/lib/" >/dev/null
}
# box_launch BATCH VMS: start the runner on the box, detached. Needs WORK/<b>.todo.json, SUB, EXTRA, opts_extra (array).
# Sets RPID RSTART RSTATE_REL; returns 0 when the runner is up (or already exited: rc file), 1 otherwise.
box_launch() {
  local b=$1 vms=$2 todo cfg out res_rel x
  load_host || return 1
  RSTATE_REL=$BOX_RUN_REL/rstate/$MACHINE.$b
  write_state                                   # batch + remote state dir are on record BEFORE anything starts on the box
  res_rel=$BOX_RUN_REL/results${SUB:+/$SUB}
  todo=$(cat "$WORK/$b.todo.json")
  cfg=$({
    printf 'export CUA22_CONTAINER_LABELS=%q\n' "$LABEL_BASE,cua22.worker=$WORKER_ID,cua22.batch=$b"
    printf 'export PYTHONPATH="$HOME/%s/lib/pysite"\n' "$BOX_ORCH_REL"
    printf 'export OPENAI_BASE_URL=%q OPENAI_API_KEY=local OSWORLD_DOCKER_USER_NET=1\n' "$VLLM_URL"
    printf 'export OSWORLD_DIR="$HOME/%s/OSWorld" PYTHON=../.venv/bin/python\n' "$BOX_VMHOST_REL"
    [ "$BOX_DOCKER" != docker ] && printf 'export DOCKER=%q\n' "$BOX_DOCKER"
    printf 'RUNNER=%s\n' "$(sed 's/"/\\"/g; s/^/"/; s/$/"/' <<<"$BOX_RUNNER")"
    printf 'PRESET=%q VMS=%q\n' "$PRESET" "$vms"
    printf 'TODO="$SD/todo.json"\n'
    printf 'RESDIR="$HOME/%s"\n' "$res_rel"
    printf 'EXTRA=('; for x in "${EXTRA[@]}" "${opts_extra[@]}"; do printf '%q ' "$x"; done; printf ')\n'
    [ -n "${TASKCFG_REL:-}" ] && printf 'EXTRA+=(--test_config_base_dir "$HOME/%s")\n' "$TASKCFG_REL"
  })
  out=$(H_TIMEOUT=60 H_exec "SD=\"\$HOME/$RSTATE_REL\"
rm -rf \"\$SD\"; mkdir -p \"\$SD\" \"\$HOME/$res_rel\" || exit 3
cat > \"\$SD/todo.json\" <<'CUA22TODO'
$todo
CUA22TODO
cat > \"\$SD/cfg.sh\" <<'CUA22CFG'
$cfg
CUA22CFG
setsid nohup bash \"\$HOME/$BOX_ORCH_REL/lib/remote_run.sh\" \"\$SD\" > \"\$SD/wrapper.out\" 2>&1 < /dev/null &
for i in \$(seq 1 60); do [ -s \"\$SD/runner.pid\" ] && break; [ -s \"\$SD/rc\" ] && break; sleep 0.5; done
if [ -s \"\$SD/runner.pid\" ]; then echo \"LAUNCHED \$(cat \$SD/runner.pid)\"
elif [ -s \"\$SD/rc\" ]; then echo \"EXITED \$(cat \$SD/rc)\"
else echo FAILED; head -5 \"\$SD/wrapper.out\"; fi") || { warn "box_launch: ssh failed"; return 1; }
  case $out in
    LAUNCHED*) set -- $out; RPID=$2; RSTART=$3; return 0 ;;
    EXITED*)   RPID=""; RSTART=""; return 0 ;;
    *) warn "box_launch: runner did not start on the box: $out"; return 1 ;;
  esac
}
# box_pull_finished AGE: copy task dirs that have a result.txt (older than AGE s) and are NOT finished here yet
box_pull_finished() {
  local age=$1 list all d rc=0
  load_host || return 1
  all=$(H_exec "cd \"$BH/$BOX_RUN_REL/results\" 2>/dev/null || exit 0
ref=\$(mktemp); touch -d \"@\$(( \$(date +%s) - $age ))\" \"\$ref\"
if [ \"$age\" = 0 ]; then find . -name result.txt -printf '%h/\\n'; else find . -name result.txt ! -newer \"\$ref\" -printf '%h/\\n'; fi | sed 's|^\\./||'; rm -f \"\$ref\"") || return 1
  list=$(mktemp "${TMPDIR:-/tmp}/cua22pull.XXXXXX")
  while IFS= read -r d; do
    [ -n "$d" ] && [ ! -f "$QR/results/${d}result.txt" ] && printf '%s\n' "$d"
  done <<<"$all" > "$list"
  if [ -s "$list" ]; then
    mkdir -p "$QR/results"
    timeout 1800 rsync -a -r --files-from="$list" --timeout=120 -e "$BSSH_STR" "${BOX_PREFIX}$BOX_RUN_REL/results/" "$QR/results/" >/dev/null 2>&1 || rc=$?
  fi
  rm -f "$list"; return $rc
}
box_pull_log() {
  [ -n "${RSTATE_REL:-}" ] && [ -n "${BATCH:-}" ] || return 0
  H_TIMEOUT=60 H_exec "cat \"$BH/$RSTATE_REL/runner.log\" 2>/dev/null" > "$LR/logs/${MACHINE}_${BATCH}.remote.log" 2>/dev/null
  return 0
}
sync_all_remote() {  # finished results + the runner log; retried a few times
  local i
  for i in 1 2 3; do
    box_pull_finished 0 && { box_pull_log; return 0; }
    warn "pull from the box failed (attempt $i/3)"; sleep $((i * 5))
  done
  return 1
}

# ----------------------------------------------------------------------------------------- results sync (laptop)
sync_finished_up() {  # only task dirs whose result.txt is >= CUA22_SYNC_MIN_AGE s old (complete); cheap; used during batches
  [ "${RMODE:-local}" = ssh ] && { box_pull_finished "${CUA22_SYNC_MIN_AGE:-30}"; return; }
  [ "$REMOTE" = 1 ] || return 0
  local list ref rc=0
  list=$(mktemp "${TMPDIR:-/tmp}/cua22sync.XXXXXX"); ref=$(mktemp "${TMPDIR:-/tmp}/cua22ref.XXXXXX")
  touch -d "@$(( $(epoch) - ${CUA22_SYNC_MIN_AGE:-30} ))" "$ref"
  ( cd "$LOCAL_RES" 2>/dev/null && find . -name result.txt ! -newer "$ref" -printf '%h/\n' | sed 's|^\./||' ) > "$list"
  if [ -s "$list" ]; then
    timeout 900 rsync -a -r --files-from="$list" --timeout=120 -e "$RSYNC_E" "$LOCAL_RES/" "${SRV_PREFIX}$QR/results/" >/dev/null 2>&1 || rc=$?
  fi
  rm -f "$list" "$ref"; return $rc
}
sync_all_up() {  # everything (results + logs); used when a batch ends or is drained
  [ "${RMODE:-local}" = ssh ] && { sync_all_remote; return; }
  [ "$REMOTE" = 1 ] || return 0
  local i rc=1
  for i in 1 2 3 4 5; do
    timeout 3600 rsync -a --partial --timeout=120 -e "$RSYNC_E" "$LOCAL_RES/" "${SRV_PREFIX}$QR/results/" && \
    timeout 600 rsync -a --timeout=120 -e "$RSYNC_E" "$LR/logs/" "${SRV_PREFIX}$QR/logs/" && { rc=0; break; }
    warn "results rsync failed (attempt $i/5)"; sleep $((i * 10))
  done
  return $rc
}

# ----------------------------------------------------------------------------------------- worker state file
# write_state: atomic local state; fields are what drain.sh needs to find our PIDs again.
write_state() {
  local tmp="$STATE_FILE.tmp$$"
  {
    echo "machine=$MACHINE"
    echo "run=$RUN"
    echo "preset=${PRESET:-}"
    echo "worker_pid=${WORKER_PID:-$$}"
    echo "worker_start=${WORKER_START:-}"
    echo "host=$(hostname 2>/dev/null)"
    echo "phase=${PHASE:-init}"
    echo "batch=${BATCH:-}"
    echo "vms=${VMS:-0}"
    echo "runner_pid=${RPID:-}"
    echo "runner_start=${RSTART:-}"
    echo "batch_start=${BATCH_START:-}"
    echo "sub=${SUB:-}"
    echo "role=${ROLE:-}"
    echo "rmode=${RMODE:-local}"
    echo "rstate=${RSTATE_REL:-}"
    echo "box=${BOX_ADDR:-}"
    echo "updated=$(epoch)"
  } > "$tmp" 2>/dev/null && mv -f "$tmp" "$STATE_FILE"
}
state_get() { grep -m1 "^$1=" "$STATE_FILE" 2>/dev/null | cut -d= -f2-; }

# orphan_cleanup: used by drain.sh when the worker itself is gone/stuck. Uses the state file.
#   kills the recorded runner (by PID + start time), removes this run+machine's labelled containers,
#   syncs finished results (laptop) and releases the recorded claim.
orphan_cleanup() {
  local rpid rstart b rs
  rpid=$(state_get runner_pid); rstart=$(state_get runner_start); b=$(state_get batch); rs=$(state_get rstate)
  if [ -z "$b" ]; then   # killed between the claim and its first state write: the claim's owner line names the worker pid
    local wp; wp=$(state_get worker_pid)
    [ -n "$wp" ] && b=$(T_exec "for f in '$QR'/claims/*/owner; do [ -f \"\$f\" ] && grep -q ' pid=$wp\$' \"\$f\" && basename \"\$(dirname \"\$f\")\"; done | head -1" 2>/dev/null)
    [ -n "$b" ] && log "state file had no batch; the claim of pid $wp is $b"
  fi
  if [ "${RMODE:-local}" = ssh ]; then
    [ -z "$rs" ] && [ -n "$b" ] && { load_host; rs=$BOX_RUN_REL/rstate/$MACHINE.$b; }
    RSTATE_REL=$rs; BATCH=${b:-${BATCH:-}}
    if H_ping; then
      [ -n "$rs" ] && box_ctl stop "$rs" 60
      remove_labeled "$LABEL_BASE"; log "removed $REMOVED container(s) labelled $LABEL_BASE on the box"
      sync_all_remote || warn "pull from the box failed; unsynced results stay on the box and are pulled at the next recovery"
    else
      warn "box '$MACHINE' is unreachable: its runner/containers cannot be stopped from here; the worker removes them (BOX-RECOVER) when the box answers again"
    fi
  else
    if [ -n "$rpid" ] && is_alive "$rpid" "$rstart"; then
      kill_tree "$rpid" "$rstart" 60
    fi
    remove_labeled "$LABEL_BASE"; log "removed $REMOVED container(s) labelled $LABEL_BASE"
    if [ "$REMOTE" = 1 ]; then sync_all_up || warn "final rsync failed; results stay in $LOCAL_RES"; fi
  fi
  if [ -n "$b" ]; then
    # release only if the claim is still ours
    local owner; owner=$(T_exec "cat '$QR/claims/$b/owner' 2>/dev/null")
    case $owner in
      "$MACHINE"*) q_release "$b" && log "released claim $b"; q_event "DRAIN(orphan) released $b" ;;
      *) log "claim $b is not ours any more (owner: ${owner:-none}); not touching it" ;;
    esac
  fi
  PHASE=drained BATCH="" RPID="" RSTART="" RSTATE_REL=""; write_state
}

# ----------------------------------------------------------------------------------------- python helper on the queue host
ORCH_SRV=${CUA22_ORCH_SRV:-/path/to/cua22/build/orchestrate}
# orch_py ARGS...: run lib/orch.py where the run lives (locally on the server, via ssh from the laptop)
orch_py() {
  local role; role=${ROLE:-$(detect_role)}
  if [ "$role" = laptop ]; then
    local q; q=$(printf '%q ' "$@")
    SSH_AUTH_SOCK=${SSH_AUTH_SOCK:-/tmp/owod-ssh-agent.sock} ${CUA22_SSH:-ssh} -o BatchMode=yes -o ConnectTimeout=20 \
      "${CUA22_SRV:-user@server.example}" bash -s <<<"python3 '$ORCH_SRV/lib/orch.py' $q"
  else
    python3 "$ORCH_LIB/orch.py" "$@"
  fi
}
