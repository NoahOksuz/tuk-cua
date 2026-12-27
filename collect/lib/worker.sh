#!/usr/bin/env bash
# Generic shared-queue worker (the implementation behind worker_server.sh / worker_laptop.sh / worker_remote.sh).
#
#   worker.sh <server|laptop|remote> <run> <preset> [VMS] [--host NAME] [--runner PATH] [--daemon] [--once] [--max-batches N]
#             [--no-foreign-guard] [--no-vllm-check] [--poll SECS] [--dry-run] [-- extra runner args]
#   role remote: this worker runs on the SERVER and drives a VM host ("box", --host gcp) over ssh; see README.
#
# Loop: read ctl (desired VM count) -> wait until the model is served and the machine is free -> claim the next
# unclaimed batch with an atomic `mkdir claims/<b>` on the queue host -> run the OSWorld runner for the batch's
# still-unfinished tasks -> sync results -> write done/<b> (with the VM count) -> repeat.
# Scale-down: `ctl/<machine>_vms` is re-read at every batch boundary (and `drain.sh` releases a running batch now).
# See README.md for the operating procedures.
set -u
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

usage() { sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }

ROLE=${1:-}; shift || usage
[ $# -ge 2 ] || usage
RUN=$1; PRESET=$2; shift 2
VMS_ARG=""
if [ $# -gt 0 ] && [[ $1 =~ ^([0-9]+|auto)$ ]]; then VMS_ARG=$1; shift; fi
DAEMON=0; ONCE=0; MAX_BATCHES=0; FOREIGN_GUARD=1; DRY=0; VLLM_CHECK=1; POLL=30; EXTRA=()
while [ $# -gt 0 ]; do
  case $1 in
    --daemon) DAEMON=1 ;;
    --once) ONCE=1 ;;
    --max-batches) MAX_BATCHES=${2:?}; shift ;;
    --no-foreign-guard) FOREIGN_GUARD=0 ;;
    --no-vllm-check) VLLM_CHECK=0 ;;
    --poll) POLL=${2:?}; shift ;;
    --host) CUA22_BOX_NAME=${2:?}; export CUA22_BOX_NAME; shift ;;
    --runner) export CUA22_RUNNER=${2:?} CUA22_BOX_RUNNER=${2:?}; shift ;;   # any script taking <preset> <meta> <resdir> <vms> [extra]
    --dry-run) DRY=1 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) die "unknown option: $1 (see lib/worker.sh header)" 2 ;;
  esac
  shift
done

setup_paths "$ROLE" "$RUN"
export DOCKER
WORK=$LR/work_${MACHINE}                   # local working copies of batch files (never the queue host's queue/ dir:
                                           # on the server LR == QR and a copy onto itself would truncate the batch)
[ "$DRY" = 1 ] && WORK=$(mktemp -d "${TMPDIR:-/tmp}/cua22dry.XXXXXX")
SYNC_EVERY=${CUA22_SYNC_EVERY:-120}        # seconds between mid-batch syncs of finished tasks (laptop)
HEARTBEAT_EVERY=${CUA22_HEARTBEAT_EVERY:-30}
TICK=${CUA22_TICK:-5}                      # runner poll period
MIN_CRASH_SECS=${CUA22_MIN_CRASH_SECS:-180}
VLLM_MAX_WAIT=${CUA22_VLLM_MAX_WAIT:-1200}
GRACE=${CUA22_KILL_GRACE:-60}
WORKER_ID="${MACHINE}.$$"
WORKER_PID=$$; WORKER_START=$(proc_start $$)
PHASE=init; BATCH=""; VMS=0; RPID=""; RSTART=""; BATCH_START=""; SUB=""; MODEL=$PRESET
DRAIN_REQ=0; EXIT_REQ=0; SIGCOUNT=0; LAST_NONCE=; NONCE_INIT=0; CTL_FAILS=0
CRASHES=0; N_BATCHES=0; MW_PID=""; MEMWATCH_LOG=${MEMWATCH_LOG:-}
if [ "$ROLE" = server ]; then DEFAULT_CTL=auto; CUR_VMS=${VMS_ARG:-3}; [ "$CUR_VMS" = auto ] && CUR_VMS=3
else DEFAULT_CTL=${CUA22_DEFAULT_VMS:-${BOX_DEFAULT_VMS:-5}}; CUR_VMS=0; fi
BOX_LOST=0; BOX_NEEDS_RECOVER=1; LAST_BOX_POLL=0; UNREACH_SINCE=""; RSTATE_REL=""
BOX_DOWN_SECS=${CUA22_BOX_DOWN_SECS:-300}  # box unreachable this long while a batch runs = preempted: release the claim

if [ "${CUA22_TEST:-}" = 1 ] && [ "$DOCKER" = docker ]; then die "CUA22_TEST=1 but DOCKER is not overridden; refusing to touch real docker"; fi

# ---------------------------------------------------------------------------- run / preset checks
T_exec "test -d '$QR/queue'" || die "run '$RUN' not found on the queue host ($QR/queue). Create it with make_queue.sh first." 2
if [ "$DRY" = 1 ]; then
  have=$(T_exec "cat '$QR/ctl/preset' 2>/dev/null"); have=${have:-$PRESET}
else
  have=$(T_exec "cd '$QR/ctl' 2>/dev/null || { mkdir -p '$QR/ctl'; cd '$QR/ctl'; }; (set -C; echo '$PRESET' > preset) 2>/dev/null; cat preset") || die "cannot read/bind the run's preset"
fi
have=${have//[$'\r\n ']/}
[ "$have" = "$PRESET" ] || die "run '$RUN' is bound to preset '$have', not '$PRESET' (one run = one preset; results dirs are keyed by it)" 2

# ---------------------------------------------------------------------------- locks (one worker per machine, any run)
[ "$DRY" = 1 ] || mkdir -p "$LR/logs" "$LR/ctl" "$WORK"
if [ "$DRY" = 0 ]; then
  LOCKDIR=${CUA22_LOCKDIR:-${XDG_RUNTIME_DIR:-/tmp}}
  exec 8> "$LOCKDIR/cua22_worker_${MACHINE}.lock"
  flock -n 8 || die "another cua22 worker is already running on machine '$MACHINE' (lock $LOCKDIR/cua22_worker_${MACHINE}.lock). Drain it first (drain.sh)." 4
  exec 9> "$LR/worker_${MACHINE}.lock"
  flock -n 9 || die "another worker for run '$RUN' on '$MACHINE' holds $LR/worker_${MACHINE}.lock" 4
fi

# ---------------------------------------------------------------------------- state / control plane
push_state() {   # state file + queue-host copy + heartbeat + ctl refresh: one round trip
  if [ "$DRY" = 1 ]; then ctl_read && check_ctl; return 0; fi
  write_state
  local content out
  content=$(cat "$STATE_FILE")
  if out=$(T_exec "cd '$QR' || exit 1
mkdir -p workers
cat > 'workers/$MACHINE.state.tmp' <<'CUA22STATE'
$content
CUA22STATE
mv 'workers/$MACHINE.state.tmp' 'workers/$MACHINE.state'
[ -n '${BATCH:-}' ] && [ -d 'claims/${BATCH:-}' ] && touch 'claims/${BATCH:-}/heartbeat'
$(ctl_dump_script)"); then
    ctl_parse <<<"$out"; CTL_FAILS=0
  else
    CTL_FAILS=$((CTL_FAILS + 1))
    [ $CTL_FAILS = 1 ] && warn "queue host unreachable; keeping last known ctl (local overrides in $LR/ctl are honoured)"
  fi
  check_ctl
}
ctl_val() {  # ctl_val NAME: queue-host value; when the queue host is unreachable, the local override file
  local v=${CTL[$1]:-}
  if [ "$CTL_FAILS" -gt 0 ] && [ -f "$LR/ctl/$1" ]; then v=$(head -c 200 "$LR/ctl/$1" | tr -d '\n '); fi
  printf '%s' "$v"
}
check_ctl() {  # called after every ctl refresh: drain nonce + global stop
  local n; n=$(ctl_val "${MACHINE}_drain")
  if [ "$NONCE_INIT" = 0 ]; then LAST_NONCE=$n; NONCE_INIT=1
  elif [ "$n" != "$LAST_NONCE" ]; then LAST_NONCE=$n; DRAIN_REQ=1; log "drain requested via ctl/${MACHINE}_drain"; fi
  [ -n "$(ctl_val stop)" ] && EXIT_REQ=1
  return 0
}
set_phase() { PHASE=$1; [ "$DRY" = 1 ] || write_state; }

on_usr1() { DRAIN_REQ=1; }
on_term() { SIGCOUNT=$((SIGCOUNT + 1)); EXIT_REQ=1; DRAIN_REQ=1; log "signal received (#$SIGCOUNT): draining the current batch and exiting"; }
trap on_usr1 USR1
trap on_term TERM INT HUP

runner_stop() {  # stop the current batch's runner tree: local PIDs, or the box's pid files over ssh
  if [ "$RMODE" = ssh ]; then
    [ -n "$RSTATE_REL" ] && { H_TIMEOUT=$((GRACE + 40)) box_ctl stop "$RSTATE_REL" "$GRACE" >/dev/null 2>&1 \
      || warn "could not stop the runner on the box (unreachable?); it is stopped at the next BOX-RECOVER"; }
  else
    [ -n "$RPID" ] && is_alive "$RPID" "$RSTART" && kill_tree "$RPID" "$RSTART" "$GRACE"
  fi
  return 0
}
emergency_cleanup() {  # runs from the EXIT trap and on fatal paths: never leave VMs or claims behind
  if [ -n "$RPID" ] || [ -n "$RSTATE_REL" ]; then runner_stop; fi
  if [ -n "$BATCH" ]; then
    remove_labeled "$LABEL_BASE"
    sync_all_up || warn "final rsync failed; results stay in $LOCAL_RES"
    q_release "$BATCH" && q_event "RELEASE $BATCH (worker exiting)"
    BATCH=""; RPID=""; RSTART=""
  fi
}
on_exit() {
  local rc=$?
  trap - EXIT TERM INT HUP USR1
  [ "$DRY" = 1 ] && { rm -rf "$WORK"; exit "$rc"; }
  emergency_cleanup
  [ -n "$MW_PID" ] && is_alive "$MW_PID" && kill "$MW_PID" 2>/dev/null
  VMS=0; PHASE=exited; push_state >/dev/null 2>&1
  q_event "worker exit rc=$rc pid=$WORKER_PID"
  exit "$rc"
}
trap on_exit EXIT

# ---------------------------------------------------------------------------- VM count policy
find_fresh_memwatch() {
  local f
  for f in "${MEMWATCH_LOG:-}" "$QR"/logs/memwatch.log "$QUEUE_RUNS"/*/logs/memwatch.log; do
    [ -n "$f" ] && [ -f "$f" ] && [ $(( $(epoch) - $(stat -c %Y "$f") )) -lt 200 ] && { printf '%s' "$f"; return 0; }
  done
  return 1
}
ensure_memwatch() {
  [ "$ROLE" = server ] || return 0
  local f; f=$(find_fresh_memwatch) && { MEMWATCH_LOG=$f; return 0; }
  [ "$DRY" = 1 ] && return 0                       # a dry run never starts anything
  if [ -z "$MW_PID" ] || ! is_alive "$MW_PID"; then
    mkdir -p "$QR/logs"
    MEMWATCH_LOG=$QR/logs/memwatch.log
    bash "$ORCH_LIB/memwatch.sh" "$MEMWATCH_LOG" "$$" >/dev/null 2>&1 9>&- 8>&- &
    MW_PID=$!
    log "no fresh memwatch log found; started own sampler pid $MW_PID -> $MEMWATCH_LOG (rule needs 15 min of samples before going up)"
  fi
}
# The memwatch rule of worker_server_dyn.sh, generalised to a [min,max] range:
#   up    if the last 15 samples all have si<1024 && so<1024 KB/s && MemAvailable>6144 MB
#   down  if MemAvailable<3072 MB, or the last 5 samples all have si or so >1024 KB/s
decide_auto() {  # decide_auto CUR MIN MAX -> new count
  local cur=$1 min=$2 max=$3 up=0 down=0
  if [ -n "$MEMWATCH_LOG" ] && [ -f "$MEMWATCH_LOG" ]; then
    up=$(tail -15 "$MEMWATCH_LOG" | awk -F'avail_MB=| disk_free_GB=| si=| so=' 'NF>=5{n++; if($4<1024 && $5<1024 && $2>6144) ok++} END{print (n>=15 && ok==n)?1:0}')
    down=$(tail -5 "$MEMWATCH_LOG" | awk -F'avail_MB=| disk_free_GB=| si=| so=' 'NF>=5{n++; if($4>1024||$5>1024) hot++; last=$2} END{print ((n>=5 && hot==n) || (n>0 && last<3072))?1:0}')
  fi
  if [ "$cur" -lt "$max" ] && [ "$up" = 1 ]; then echo $((cur + 1))
  elif [ "$cur" -gt "$min" ] && [ "$down" = 1 ]; then echo $((cur - 1))
  else echo "$cur"; fi
}
# desired_vms: sets WANT to a number (0 = parked) or "exit"  (NOT run in a subshell: it keeps CUR_VMS / MW_PID)
WANT=0
desired_vms() {
  local v; v=$(ctl_val "${MACHINE}_vms"); v=${v:-$DEFAULT_CTL}
  case $v in
    exit) WANT=exit ;;
    auto)
      if [ "$ROLE" = server ]; then
        local min=${CUA22_SERVER_VMS_MIN:-3} max=${CUA22_SERVER_VMS_MAX:-4} n
        [ "$CUR_VMS" -lt "$min" ] && [ "$CUR_VMS" -ge 1 ] && min=$CUR_VMS
        ensure_memwatch
        n=$(decide_auto "$CUR_VMS" "$min" "$max")
        if [ "$n" != "$CUR_VMS" ]; then
          log "auto: server VMs $CUR_VMS -> $n (memwatch: $(tail -1 "$MEMWATCH_LOG" 2>/dev/null))"
          [ "$DRY" = 1 ] || q_event "VMS auto $CUR_VMS->$n (memwatch: $(tail -1 "$MEMWATCH_LOG" 2>/dev/null))"
        fi
        CUR_VMS=$n; WANT=$n
      else WANT=$DEFAULT_CTL; fi ;;
    *[!0-9]*) warn "bad value '$v' in ctl/${MACHINE}_vms; treating as 0 (parked)"; WANT=0 ;;
    *) WANT=$v ;;
  esac
}

# ---------------------------------------------------------------------------- readiness (never hold a claim while waiting)
vllm_ready() {
  [ "$VLLM_CHECK" = 1 ] || return 0
  local out
  if [ "$RMODE" = ssh ]; then   # the endpoint as the BOX sees it (reverse tunnel 127.0.0.1:18080 -> server vLLM)
    out=$(H_TIMEOUT=40 H_exec "curl -sf --max-time 10 '$VLLM_URL/models'" 2>/dev/null) || { VLLM_WHY="endpoint $VLLM_URL not answering on the box (tunnel down?)"; return 1; }
  else
    out=$(curl -sf --max-time 10 "$VLLM_URL/models" 2>/dev/null) || { VLLM_WHY="endpoint $VLLM_URL not answering"; return 1; }
  fi
  grep -Eq "\"id\": ?\"$PRESET\"" <<<"$out" && return 0
  VLLM_WHY="endpoint serves [$(grep -Eo '"id": ?"[^"]*"' <<<"$out" | grep -v modelperm | sed 's/"id": *//; s/"//g' | head -4 | tr '\n' ' ')], not '$PRESET'"
  return 1
}
legacy_guard() {  # prints why we must wait, or nothing
  [ "$FOREIGN_GUARD" = 1 ] || return 0
  [ "$RMODE" = ssh ] && return 0           # legacy workers are processes of THIS host, not of the box
  local lw; lw=$(legacy_workers | tr '\n' ' ')
  [ -n "${lw// /}" ] && { printf 'legacy worker process(es) still running: %s' "$lw"; return 0; }
  return 0
}

# ---------------------------------------------------------------------------- box (remote role)
box_recover() {   # first contact, or the box is back after a preemption / outage
  log "box '$MACHINE' ($BOX_ADDR): recovering (sync code, stop leftover runners by pid file, remove leftover labelled containers, pull unsynced results)"
  box_sync_code || { warn "could not sync the orchestration scripts to the box"; return 1; }
  H_TIMEOUT=$((GRACE + 40)) box_ctl stop-all "$BOX_RUN_REL/rstate" "$GRACE" >/dev/null 2>&1 || warn "stop-all on the box failed"
  remove_labeled "$LABEL_BASE"
  [ "$REMOVED" -gt 0 ] && log "removed $REMOVED leftover container(s) on the box"
  box_pull_finished 0 || warn "pull of leftover results failed (they stay on the box)"
  q_event "BOX-RECOVER removed_containers=$REMOVED"
  BOX_NEEDS_RECOVER=0
  return 0
}
box_gate() {      # 0 = the box can take a batch; otherwise waits one poll and returns 1
  local out why="" gb
  if ! out=$(box_probe 2>/dev/null); then
    [ "$PHASE" != box_down ] && log "box '$MACHINE' ($BOX_ADDR) does not answer; no claim is held, waiting for it to come back"
    BOX_NEEDS_RECOVER=1; VMS=0; set_phase box_down; nap "$POLL"; return 1
  fi
  grep -q 'docker=ok' <<<"$out" || why="docker not usable on the box"
  grep -q 'kvm=ok' <<<"$out" || why="$why; /dev/kvm missing or not writable"
  grep -q 'rsync=ok' <<<"$out" || why="$why; rsync missing on the box"
  gb=$(sed -n 's/^disk_gb=//p' <<<"$out"); [ -n "$gb" ] && [ "$gb" -lt "${CUA22_BOX_MIN_DISK_GB:-8}" ] && why="$why; only ${gb} GB free on the box"
  if [ -n "$why" ]; then
    [ $(( $(epoch) - ${last_idle_log:-0} )) -ge 60 ] && { log "box not usable:${why#;}"; last_idle_log=$(epoch); }
    set_phase waiting_box; nap "$POLL"; return 1
  fi
  if [ "$BOX_NEEDS_RECOVER" = 1 ] || grep -q 'orch=missing' <<<"$out"; then
    box_recover || { set_phase waiting_box; nap "$POLL"; return 1; }
  fi
  return 0
}
rb_running() {    # monitor predicate: 0 while the batch's runner runs. remote: polls the box, sets BATCH_RC / BOX_LOST
  if [ "$RMODE" != ssh ]; then is_alive "$RPID" "$RSTART"; return; fi
  local now out rc; now=$(epoch)
  [ $(( now - LAST_BOX_POLL )) -lt "${CUA22_BOX_POLL:-10}" ] && return 0
  LAST_BOX_POLL=$now
  out=$(H_TIMEOUT=45 box_ctl alive "$RSTATE_REL" 2>/dev/null); rc=$?
  if [ "$rc" -ne 0 ]; then
    [ -z "$UNREACH_SINCE" ] && { UNREACH_SINCE=$now; warn "box '$MACHINE' stopped answering (batch $BATCH keeps its claim for ${BOX_DOWN_SECS}s)"; }
    if [ $(( now - UNREACH_SINCE )) -ge "$BOX_DOWN_SECS" ]; then BOX_LOST=1; return 1; fi
    return 0
  fi
  [ -n "$UNREACH_SINCE" ] && { log "box '$MACHINE' answers again after $(( now - UNREACH_SINCE ))s"; UNREACH_SINCE=""; }
  case $out in
    alive*|starting*) return 0 ;;
    exited\ *) BATCH_RC=${out#exited }; return 1 ;;
    *) BOX_LOST=2; return 1 ;;               # runner gone without an exit code: the box rebooted / the runner was SIGKILLed
  esac
}
box_lost_batch() {  # preempted / unreachable too long: give the batch back so another machine can take it
  local b=$BATCH
  warn "BOX LOST during batch $b ($([ "$BOX_LOST" = 2 ] && echo 'runner vanished without exit code; box rebooted?' || echo "unreachable for ${BOX_DOWN_SECS}s; Spot preemption?")): releasing the claim"
  if [ "$BOX_LOST" = 2 ]; then
    remove_labeled "$LABEL_BASE"; sync_all_remote || true
  fi
  q_release "$b" || warn "could not release claim $b!"
  q_event "BOX-LOST $b reason=$BOX_LOST secs_unreachable=$([ -n "$UNREACH_SINCE" ] && echo $(( $(epoch) - UNREACH_SINCE )) || echo 0)"
  BATCH=""; RPID=""; RSTART=""; RSTATE_REL=""; VMS=0; BATCH_ABORTED=1; BOX_NEEDS_RECOVER=1; BOX_LOST=0; UNREACH_SINCE=""
  set_phase box_down; push_state
}

# ---------------------------------------------------------------------------- one batch
BATCH_RC=0; BATCH_ABORTED=0
run_batch() {   # run_batch NAME VMS ; expects the claim to be ours
  local b=$1 vms=$2 fin_pre total opts_extra=() line rc=0 t0 last_sync last_beat logf
  BATCH=$b; VMS=$vms; BATCH_ABORTED=0; BATCH_RC=0
  mkdir -p "$WORK" "$LR/logs"
  # --- fetch + filter (only tasks without result.txt run; results of a drained/partial batch are kept)
  if ! q_fetch "queue/$b.json" "$WORK/$b.json" || ! python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$WORK/$b.json" 2>/dev/null; then
    warn "could not fetch batch $b; releasing the claim"; [ "$DRY" = 1 ] || q_release "$b"; BATCH=""; BATCH_ABORTED=1; return 1
  fi
  T_exec "cat '$QR/queue/$b.opts.json' 2>/dev/null" > "$WORK/$b.opts.json" 2>/dev/null || true
  [ -s "$WORK/$b.opts.json" ] || echo '{}' > "$WORK/$b.opts.json"
  SUB=$(python3 "$ORCH_LIB/orch.py" opt-get "$WORK/$b.opts.json" result_subdir --default "")
  MODEL=$(python3 "$ORCH_LIB/orch.py" opt-get "$WORK/$b.opts.json" model --default "$PRESET")   # result-dir key
  mapfile -t opts_extra < <(python3 "$ORCH_LIB/orch.py" opt-get "$WORK/$b.opts.json" extra_args)
  # generated tasks: a task-config tree (examples/<domain>/<id>.json) that lives on the server. Per batch (opts) or per run
  # (ctl/task_config_dir, set by make_queue.sh --task-config-dir). Local roles pass it through, a box gets a synced copy.
  TCD=$(python3 "$ORCH_LIB/orch.py" opt-get "$WORK/$b.opts.json" task_config_dir --default "")
  [ -z "$TCD" ] && TCD=$(T_exec "head -1 '$QR/ctl/task_config_dir' 2>/dev/null")
  TASKCFG_REL=""
  if [ -n "$TCD" ] && [ "$DRY" = 0 ]; then
    if [ "$RMODE" = ssh ]; then
      if box_sync_tasks "$TCD"; then TASKCFG_REL=$BOX_RUN_REL/taskcfg
      else warn "batch $b: could not sync the task configs $TCD to the box; releasing the claim"; q_release "$b"; q_event "TASKCFG-FAIL $b"; BATCH=""; BATCH_ABORTED=1; nap "$POLL"; return 1; fi
    else opts_extra+=(--test_config_base_dir "$TCD"); fi
  elif [ -n "$TCD" ] && [ "$RMODE" != ssh ]; then opts_extra+=(--test_config_base_dir "$TCD"); fi
  T_exec "cd '$QR/results' 2>/dev/null && find . -name result.txt; true" > "$WORK/$b.finished" 2>/dev/null
  line=$(python3 "$ORCH_LIB/orch.py" filter-batch --batch "$WORK/$b.json" --finished "$WORK/$b.finished" \
         --preset "$MODEL" --sub "$SUB" --out "$WORK/$b.todo.json"); rc=$?
  fin_pre=$(sed -n 's/.*finished=\([0-9]*\).*/\1/p' <<<"$line"); total=$(sed -n 's/.*total=\([0-9]*\).*/\1/p' <<<"$line")
  if [ "$rc" = 10 ]; then
    log "batch $b: all $total tasks already have results; marking done"
    [ "$DRY" = 1 ] || q_done "$b" "rc=0 status=ok machine=$MACHINE vms=0 ts=$(now_ts) secs=0 tasks=$total finished=$total missing=0 note=already_finished"
    BATCH=""; return 0
  fi
  # never boot more VMs than there are tasks left (the runner boots one VM per env process BEFORE it looks at the queue)
  local n_todo; n_todo=$(sed -n 's/^todo=\([0-9]*\).*/\1/p' <<<"$line")
  if [ -n "$n_todo" ] && [ "$n_todo" -ge 1 ] && [ "$vms" -gt "$n_todo" ]; then
    log "batch $b: only $n_todo task(s) left, using $n_todo VM(s) instead of $vms"; vms=$n_todo; VMS=$vms
  fi
  if [ "$DRY" = 1 ]; then log "[dry-run] would run: $RUNNER $PRESET $WORK/$b.todo.json $LOCAL_RES${SUB:+/$SUB} $vms ${EXTRA[*]:-} ${opts_extra[*]:-} ($line)"; BATCH=""; return 0; fi
  RESULT_DIR=$LOCAL_RES${SUB:+/$SUB}
  mkdir -p "$RESULT_DIR"
  logf=$LR/logs/${MACHINE}_${b}.log
  echo "=== $(now_ts) worker pid $$ batch $b vms=$vms sub='${SUB}' todo=$line extra=(${EXTRA[*]:-} ${opts_extra[*]:-})" >> "$logf"
  # --- start the runner (own PID; labels make its containers identifiable)
  BATCH_START=$(epoch); t0=$BATCH_START
  if [ "$RMODE" = ssh ]; then
    if ! box_launch "$b" "$vms"; then
      warn "batch $b: could not start the runner on the box; releasing the claim"
      q_release "$b"; q_event "LAUNCH-FAIL $b"; BATCH=""; RSTATE_REL=""; BATCH_ABORTED=1; BOX_NEEDS_RECOVER=1
      nap "$POLL"; return 1
    fi
    BOX_LOST=0; UNREACH_SINCE=""; LAST_BOX_POLL=0
  else
  (
    export CUA22_CONTAINER_LABELS="$LABEL_BASE,cua22.worker=$WORKER_ID,cua22.batch=$b"
    export PYTHONPATH="$PYSITE${PYTHONPATH:+:$PYTHONPATH}"
    export OPENAI_BASE_URL="${OPENAI_BASE_URL:-$VLLM_URL}" OPENAI_API_KEY="${OPENAI_API_KEY:-local}"
    if [ "$ROLE" = laptop ]; then
      export OSWORLD_DOCKER_USER_NET=1 OSWORLD_DIR="${OSWORLD_DIR:-$VMHOST/OSWorld}" PYTHON="${PYTHON:-../.venv/bin/python}"
      export OPENAI_BASE_URL="$VLLM_URL"
    fi
    exec 8>&- 9>&-
    exec "$RUNNER" "$PRESET" "$WORK/$b.todo.json" "$RESULT_DIR" "$vms" "${EXTRA[@]}" "${opts_extra[@]}"
  ) >> "$logf" 2>&1 &
  RPID=$!; RSTART=$(proc_start "$RPID")
  fi
  set_phase running; push_state
  log "batch $b: runner pid ${RPID:-?}${RSTATE_REL:+ on $MACHINE}, $vms VM(s), $line"
  q_event "RUN $b vms=$vms runner_pid=${RPID:-?} $line"
  # --- monitor
  LABEL_OK=0; FOREIGN0=$(count_foreign 2>/dev/null || echo 0)
  last_sync=$(epoch); last_beat=$(epoch)
  while rb_running; do
    nap "$TICK"
    if [ "$DRAIN_REQ" = 1 ]; then drain_batch "ctl/signal"; return 0; fi
    if [ $(( $(epoch) - last_beat )) -ge "$HEARTBEAT_EVERY" ]; then
      last_beat=$(epoch); push_state
      [ "$DRAIN_REQ" = 1 ] && { drain_batch "ctl/drain"; return 0; }
      [ "$LABEL_OK" = 0 ] && [ $(( $(epoch) - t0 )) -ge "${CUA22_LABEL_CHECK_SECS:-120}" ] && check_labels
    fi
    if { [ "$REMOTE" = 1 ] || [ "$RMODE" = ssh ]; } && [ $(( $(epoch) - last_sync )) -ge "$SYNC_EVERY" ]; then
      last_sync=$(epoch); sync_finished_up || warn "mid-batch sync failed (will retry)"
    fi
  done
  if [ "$RMODE" = ssh ]; then
    if [ "$BOX_LOST" != 0 ]; then box_lost_batch; return 0; fi
  else
    wait "$RPID"; BATCH_RC=$?
  fi
  RPID=""; RSTART=""
  finish_batch "$b" "$vms" "$t0" "$total" "$fin_pre"
}

check_labels() {  # once per batch: did the sitecustomize shim really label the runner's containers?
  local mine foreign
  mine=$(containers_with "$LABEL_BASE" | wc -l)
  if [ "$mine" -gt 0 ]; then LABEL_OK=1; log "label check ok: $mine labelled container(s) of this batch"; return 0; fi
  foreign=$(count_foreign 2>/dev/null || echo 0)
  if [ "$foreign" -gt "$FOREIGN0" ]; then
    LABEL_OK=2
    warn "LABEL CHECK FAILED: new OSWorld container(s) appeared but none carries $LABEL_BASE -- the PYTHONPATH shim did not apply. drain.sh/worker cleanup cannot find these containers; remove them with 'docker ps' + 'docker rm -f' by hand if you stop this batch."
    q_event "LABEL-MISSING $BATCH (foreign containers $FOREIGN0 -> $foreign, none labelled)"
  fi
  return 0
}

drain_batch() {  # release the current batch NOW: stop the runner by PID, remove our containers, keep finished tasks
  local b=$BATCH
  log "DRAIN: releasing batch $b (finished tasks are kept)"
  set_phase draining; push_state
  runner_stop
  RPID=""; RSTART=""
  remove_labeled "$LABEL_BASE"; log "removed $REMOVED container(s)"
  sync_all_up || warn "final rsync failed; results stay in $LOCAL_RES"
  q_release "$b" || warn "could not release claim $b on the queue host! (finalize.sh --release-stale will)"
  q_event "DRAIN $b released vms=$VMS removed_containers=$REMOVED"
  BATCH=""; VMS=0; BATCH_ABORTED=1; DRAIN_REQ=0; RSTATE_REL=""
  set_phase idle; push_state
}

finish_batch() {  # finish_batch B VMS T0 TOTAL PRE
  local b=$1 vms=$2 t0=$3 total=$4 pre=$5 secs fin_line fin missing status new
  secs=$(( $(epoch) - t0 ))
  remove_labeled "$LABEL_BASE"; [ "$REMOVED" -gt 0 ] && warn "batch $b: removed $REMOVED leftover container(s)"
  set_phase syncing; write_state
  if ! sync_all_up; then
    warn "final rsync of batch $b failed 5x; keeping the claim (stale) -- results are safe in $LOCAL_RES. Fix the tunnel, then 'finalize.sh $RUN --release-stale 60'."
    q_event "SYNC-FAIL $b"; BATCH=""; EXIT_REQ=1; BATCH_ABORTED=1; return 1
  fi
  fin_line=$(python3 "$ORCH_LIB/orch.py" count-done --batch "$WORK/$b.json" --results "$LOCAL_RES" --preset "$MODEL" --sub "$SUB")
  fin=$(sed -n 's/.*finished=\([0-9]*\).*/\1/p' <<<"$fin_line")
  missing=$(( total - fin )); new=$(( fin - pre ))
  status=ok; [ "$missing" -gt 0 ] && status=partial; [ "$BATCH_RC" != 0 ] && status=rc$BATCH_RC
  # a quick exit that finished nothing is a crash whatever the rc (rc 0 + no VM up used to be marked done partial new=0)
  if [ "$new" -le 0 ] && [ "$missing" -gt 0 ] && [ "$secs" -lt "$MIN_CRASH_SECS" ]; then
    CRASHES=$((CRASHES + 1))
    warn "batch $b: runner exited rc=$BATCH_RC after ${secs}s without finishing anything (crash #$CRASHES); releasing the claim instead of marking it done. See $LR/logs/${MACHINE}_${b}.log"
    q_release "$b"; q_event "CRASH $b rc=$BATCH_RC secs=$secs (#$CRASHES)"
    BATCH=""; BATCH_ABORTED=1
    if [ "$CRASHES" -ge 3 ]; then warn "3 consecutive crashes: stopping this worker (fix the cause, then restart)"; EXIT_REQ=1; EXIT_RC=5; fi
    nap $(( CRASHES * ${CUA22_CRASH_NAP_UNIT:-60} ))
    return 1
  fi
  CRASHES=0
  local rec="rc=$BATCH_RC status=$status machine=$MACHINE vms=$vms ts=$(now_ts) secs=$secs tasks=$total finished=$fin missing=$missing new=$new worker=$WORKER_PID"
  local i
  for i in 1 2 3 4 5 6; do q_done "$b" "$rec" && break; warn "writing done/$b failed (attempt $i)"; sleep 20; done
  q_event "DONE $b $rec"
  log "batch $b finished: $rec"
  BATCH=""; VMS=0; RSTATE_REL=""
  set_phase idle; push_state
  return 0
}

# ---------------------------------------------------------------------------- main
EXIT_RC=0
log "worker $WORKER_ID: role=$ROLE run=$RUN preset=$PRESET queue=$QR local=$LR cap=$CAP${VMS_ARG:+ start-vms=$VMS_ARG}"
# an explicit [vms] on the command line is a fresh decision: it replaces whatever ctl file a previous session left
if [ -n "$VMS_ARG" ] && [ "$DRY" = 0 ]; then
  if [ "$ROLE" = server ]; then ctl_set "${MACHINE}_vms" auto >/dev/null || true
  else ctl_set "${MACHINE}_vms" "$VMS_ARG" >/dev/null || true; fi
fi
[ "$ROLE" != server ] && [ -z "$VMS_ARG" ] && log "VM count comes from ctl/${MACHINE}_vms (default $DEFAULT_CTL)"
push_state
[ "$DRY" = 0 ] && q_event "worker start pid=$WORKER_PID preset=$PRESET role=$ROLE"
last_idle_log=0
while :; do
  [ "$EXIT_REQ" = 1 ] && break
  [ "$MAX_BATCHES" -gt 0 ] && [ "$N_BATCHES" -ge "$MAX_BATCHES" ] && break
  [ "$ONCE" = 1 ] && [ "$N_BATCHES" -ge 1 ] && break
  push_state; DRAIN_REQ=0            # a drain asked for while nothing runs has nothing to do; ctl was already updated
  [ "$EXIT_REQ" = 1 ] && break
  desired_vms; want=$WANT
  if [ "$want" = exit ]; then log "ctl says exit"; break; fi
  if [ "$want" -eq 0 ]; then
    [ "$PHASE" != parked ] && log "parked (ctl/${MACHINE}_vms=0): no VMs, no claims. Resume with: ctl.sh $RUN $MACHINE <N>"
    VMS=0; set_phase parked; nap "$POLL"; continue
  fi
  [ "$want" -gt "$CAP" ] && { warn "ctl/${MACHINE}_vms=$want exceeds the machine cap $CAP; using $CAP"; want=$CAP; }
  # readiness gates
  if [ "$RMODE" = ssh ] && [ "$DRY" = 0 ]; then box_gate || continue; fi
  if [ "$DRY" = 1 ]; then
    vllm_ready && vg=ok || vg="NOT ready: $VLLM_WHY"
    [ "$RMODE" = ssh ] && log "[dry-run] box probe: $(box_probe 2>&1 | tr '\n' ' ')"
    log "[dry-run] gates: model=$vg; legacy workers=$(legacy_guard || true); foreign OSWorld containers=$(count_foreign 2>/dev/null || echo '?')"
  elif ! vllm_ready; then
    [ $(( $(epoch) - last_idle_log )) -ge 60 ] && { log "waiting for the model: $VLLM_WHY"; last_idle_log=$(epoch); }
    set_phase waiting_vllm; waited=$(( ${waited:-0} + POLL )); [ "$waited" -ge "$VLLM_MAX_WAIT" ] && { warn "model not served for ${VLLM_MAX_WAIT}s; giving up"; EXIT_RC=3; break; }
    nap "$POLL"; continue
  fi
  waited=0
  if [ "$FOREIGN_GUARD" = 1 ] && [ "$DRY" = 0 ]; then
    why=$(legacy_guard)
    foreign=$(count_foreign 2>/dev/null || echo 0)
    if [ -n "$why" ] || [ "$foreign" -ge "$CAP" ]; then
      [ $(( $(epoch) - last_idle_log )) -ge 60 ] && { log "machine busy: ${why:-$foreign foreign OSWorld container(s)}; waiting"; last_idle_log=$(epoch); }
      set_phase waiting_machine; nap "$POLL"; continue
    fi
    if [ "$foreign" -gt 0 ] && [ $((CAP - foreign)) -lt "$want" ]; then
      want=$((CAP - foreign)); log "$foreign foreign OSWorld container(s) present: limiting to $want VM(s)"
    fi
  fi
  # claim
  if ! todo=$(q_unclaimed); then warn "cannot list the queue (queue host unreachable?); retrying"; set_phase idle; nap "$POLL"; continue; fi
  if [ -z "$todo" ]; then
    if [ "$DAEMON" = 1 ]; then set_phase idle; nap "$POLL"; continue; fi
    log "queue empty (nothing unclaimed)"; break
  fi
  if [ "$DRY" = 1 ]; then
    b=$(head -1 <<<"$todo"); log "[dry-run] ready: next batch would be $b with $want VM(s); unclaimed: $(wc -l <<<"$todo")"
    run_batch_dry=1; BATCH=$b; run_batch "$b" "$want"; BATCH=""; break
  fi
  claimed=""
  for b in $todo; do
    set_phase claiming
    if q_claim "$b" "$MACHINE $(now_ts) vms=$want pid=$WORKER_PID"; then claimed=$b; break; fi
  done
  [ -z "$claimed" ] && { nap 5; continue; }
  VMS=$want; BATCH=$claimed; write_state        # the claim is on record in the state file straight away (drain.sh needs it)
  q_event "CLAIM $claimed vms=$want"
  log "claimed $claimed with $want VM(s)"
  run_batch "$claimed" "$want"
  [ "$BATCH_ABORTED" = 1 ] || N_BATCHES=$((N_BATCHES + 1))      # a drained / lost / crashed batch does not count for --once
  BATCH=""
done
log "worker exiting (batches run: $N_BATCHES)"
exit "$EXIT_RC"
