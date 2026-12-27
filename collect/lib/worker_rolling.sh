#!/usr/bin/env bash
# Rolling-claims worker for a VM host ("box") driven from the server over ssh -- entry: worker_remote_v2.sh (2026-12-05).
#
#   worker_rolling.sh <run> <preset> [VMS] [--host NAME] [--runner PATH] [--daemon] [--once] [--max-batches N]
#                     [--no-foreign-guard] [--no-vllm-check] [--poll SECS] [--dry-run] [--no-rolling]
#                     [--max-active N] [--max-runners N] [-- extra runner args]
#
# Same queue, claims, ctl, drain, done/ and state files as worker_remote.sh (lib/worker.sh, role remote), but the box is
# kept at its ctl VM count CONTINUOUSLY instead of batch by batch: when a VM slot frees up (the batch's last tasks are
# running and its env processes exit one by one), the slot is given to a new runner right away -- on the same batch while
# it still has tasks to hand out, else on the next batch, which is claimed early. Runners of one batch share a FEED on the
# box (lib/feed_runner.py: each task is handed out once); several batches can be active (default max 3), each keeps its
# own claim, opts (extra_args, result_subdir, model, task_config_dir) and done/<b> line. VM slots in use = live env
# processes reported by the runners (a runner counts at full size until it reports), never less than the number of this
# run+machine's running labelled containers; new runners only get   min(ctl VMs, cap - foreign) - in use   slots.
#
# ctl/<machine>_vms: N | 0 (park) | exit, read continuously. A higher N fills the new slots at once; a lower N, 0 or exit
# never stops a running runner (gentle, as before): no new runner starts until the slots in use are below N; with 0 / exit
# the active batches are finished and no new batch is claimed (then parked / exit). drain.sh, SIGTERM: all runners are
# stopped, all claims released (finished tasks kept).
# Rolling needs a feed-aware runner: presets of run_cua22_agent.sh that honour RUNNER_PY (holo4-27b, holo-3.1-4b,
# holo-3.1-0.8b, qwen3.5-*), the default runner (or CUA22_ROLLING_RUNNER_OK=1), and the first runner must report
# feed.started; otherwise (or --no-rolling) the worker runs one batch at a time with one runner, exactly like worker.sh.
set -u
# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# shellcheck source=rolling.sh
source "$ORCH_LIB/rolling.sh"

usage() { sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }

ROLE=remote
[ $# -ge 2 ] || usage
RUN=$1; PRESET=$2; shift 2
VMS_ARG=""
if [ $# -gt 0 ] && [[ $1 =~ ^[0-9]+$ ]]; then VMS_ARG=$1; shift; fi
DAEMON=0; ONCE=0; MAX_BATCHES=0; FOREIGN_GUARD=1; DRY=0; VLLM_CHECK=1; POLL=30; EXTRA=(); ROLLING_WANTED=1
MAX_ACTIVE=${CUA22_MAX_ACTIVE:-3}; MAX_RUNNERS=${CUA22_MAX_RUNNERS:-8}; CUSTOM_RUNNER=0
while [ $# -gt 0 ]; do
  case $1 in
    --daemon) DAEMON=1 ;;
    --once) ONCE=1 ;;
    --max-batches) MAX_BATCHES=${2:?}; shift ;;
    --no-foreign-guard) FOREIGN_GUARD=0 ;;
    --no-vllm-check) VLLM_CHECK=0 ;;
    --poll) POLL=${2:?}; shift ;;
    --host) CUA22_BOX_NAME=${2:?}; export CUA22_BOX_NAME; shift ;;
    --runner) export CUA22_RUNNER=${2:?} CUA22_BOX_RUNNER=${2:?}; CUSTOM_RUNNER=1; shift ;;
    --dry-run) DRY=1 ;;
    --no-rolling) ROLLING_WANTED=0 ;;
    --max-active) MAX_ACTIVE=${2:?}; shift ;;
    --max-runners) MAX_RUNNERS=${2:?}; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    *) die "unknown option: $1 (see lib/worker_rolling.sh header)" 2 ;;
  esac
  shift
done

setup_paths remote "$RUN"
export DOCKER
WORK=$LR/work_${MACHINE}
[ "$DRY" = 1 ] && WORK=$(mktemp -d "${TMPDIR:-/tmp}/cua22dry.XXXXXX")
SYNC_EVERY=${CUA22_SYNC_EVERY:-120}
HEARTBEAT_EVERY=${CUA22_HEARTBEAT_EVERY:-30}
TICK=${CUA22_TICK:-5}
BOX_POLL=${CUA22_BOX_POLL:-10}
MIN_CRASH_SECS=${CUA22_MIN_CRASH_SECS:-180}
VLLM_MAX_WAIT=${CUA22_VLLM_MAX_WAIT:-1200}
GRACE=${CUA22_KILL_GRACE:-60}
BOX_DOWN_SECS=${CUA22_BOX_DOWN_SECS:-300}  # box unreachable this long while batches run = preempted: release every claim
BOOT_GRACE=${CUA22_BOOT_GRACE:-300}      # a runner this young has envs that have not taken a task yet
ENVS_STALE=${CUA22_ENVS_STALE:-90}       # an envs report older than this: count the runner at full size
WORKER_ID="${MACHINE}.$$"
WORKER_PID=$$; WORKER_START=$(proc_start $$)
PHASE=init; BATCH=""; VMS=0; RPID=""; RSTART=""; BATCH_START=""; SUB=""; MODEL=$PRESET; RSTATE_REL=""
DRAIN_REQ=0; EXIT_REQ=0; SIGCOUNT=0; LAST_NONCE=; NONCE_INIT=0; CTL_FAILS=0
CRASHES=0; N_CLAIMED=0; N_DONE=0; EXIT_RC=0; NEXT_START=0
DEFAULT_CTL=${CUA22_DEFAULT_VMS:-${BOX_DEFAULT_VMS:-5}}
BOX_LOST=0; BOX_NEEDS_RECOVER=1; UNREACH_SINCE=""; LAST_POLL=0; LAST_POLL_OK=0; USED=0; FOREIGN=0; CONT=0

if [ "${CUA22_TEST:-}" = 1 ] && [ "$DOCKER" = docker ]; then die "CUA22_TEST=1 but DOCKER is not overridden; refusing to touch real docker"; fi

# ---------------------------------------------------------------------------- rolling or classic?
ROLLING=0; ROLLING_WHY=""
case $PRESET in
  holo4-27b|holo-3.1-4b|holo-3.1-0.8b|qwen3.5-4b|qwen3.5-0.8b) ;;
  *) [ "${CUA22_ROLLING_PRESET_OK:-0}" = 1 ] || ROLLING_WHY="preset '$PRESET' is not run by run_multienv_holo.py through RUNNER_PY" ;;
esac
if [ "$CUSTOM_RUNNER" = 1 ] && [ "${CUA22_ROLLING_RUNNER_OK:-0}" != 1 ]; then ROLLING_WHY="custom --runner"; fi
[ "$ROLLING_WANTED" = 0 ] && ROLLING_WHY="--no-rolling"
[ -z "$ROLLING_WHY" ] && ROLLING=1
ROLLING_VERIFIED=0          # set once a runner reported feed.started (only then are overlapping runners started)

# ---------------------------------------------------------------------------- run / preset checks, locks (as worker.sh)
T_exec "test -d '$QR/queue'" || die "run '$RUN' not found on the queue host ($QR/queue). Create it with make_queue.sh first." 2
if [ "$DRY" = 1 ]; then
  have=$(T_exec "cat '$QR/ctl/preset' 2>/dev/null"); have=${have:-$PRESET}
else
  have=$(T_exec "cd '$QR/ctl' 2>/dev/null || { mkdir -p '$QR/ctl'; cd '$QR/ctl'; }; (set -C; echo '$PRESET' > preset) 2>/dev/null; cat preset") || die "cannot read/bind the run's preset"
fi
have=${have//[$'\r\n ']/}
[ "$have" = "$PRESET" ] || die "run '$RUN' is bound to preset '$have', not '$PRESET' (one run = one preset; results dirs are keyed by it)" 2
[ "$DRY" = 1 ] || mkdir -p "$LR/logs" "$LR/ctl" "$WORK"
if [ "$DRY" = 0 ]; then
  LOCKDIR=${CUA22_LOCKDIR:-${XDG_RUNTIME_DIR:-/tmp}}
  exec 8> "$LOCKDIR/cua22_worker_${MACHINE}.lock"
  flock -n 8 || die "another cua22 worker is already running on machine '$MACHINE' (lock $LOCKDIR/cua22_worker_${MACHINE}.lock). Drain it first (drain.sh)." 4
  exec 9> "$LR/worker_${MACHINE}.lock"
  flock -n 9 || die "another worker for run '$RUN' on '$MACHINE' holds $LR/worker_${MACHINE}.lock" 4
fi

# ---------------------------------------------------------------------------- active batches / runners
ACTIVE=()                                   # claimed batches, oldest first
declare -A B_T0=() B_TOTAL=() B_PRE=() B_SUB=() B_MODEL=() B_NTODO=() B_NRUN=() B_FEEDTOT=() B_TAKEN=() B_VMSECS=()
declare -A B_PEAK=() B_LABEL=() B_RC=() B_TCFG=() B_FEED=() B_RUNNING=()
RUNNERS=()                                  # live runner keys "<batch>.r<k>"
declare -A R_B=() R_K=() R_VMS=() R_RS=() R_PID=() R_T0=() R_ST=() R_RC=() R_ENVS=() R_ENVSAGE=() R_FEEDOK=() R_TOOK=() R_LIVE=()

arr_del() {  # arr_del NAME VALUE: remove VALUE from the indexed array NAME
  local -n _a=$1; local x out=()
  for x in "${_a[@]}"; do [ "$x" = "$2" ] || out+=("$x"); done
  _a=("${out[@]}")
}
runners_of() { local k; for k in "${RUNNERS[@]}"; do [ "${R_B[$k]}" = "$1" ] && printf '%s\n' "$k"; done; }
n_runners_of() { runners_of "$1" | wc -l; }

# ---------------------------------------------------------------------------- state / control plane
write_state() {   # common.sh's fields (drain.sh, status.sh) + the rolling ones
  local tmp="$STATE_FILE.tmp$$" k rss=() p1=""
  BATCH=${ACTIVE[0]:-}
  for k in "${RUNNERS[@]}"; do rss+=("${R_RS[$k]}"); [ -z "$p1" ] && p1=${R_PID[$k]}; done
  RPID=$p1; RSTATE_REL=${rss[0]:-}
  {
    echo "machine=$MACHINE"; echo "run=$RUN"; echo "preset=${PRESET:-}"
    echo "worker_pid=$WORKER_PID"; echo "worker_start=$WORKER_START"; echo "host=$(hostname 2>/dev/null)"
    echo "phase=${PHASE:-init}"; echo "batch=${BATCH:-}"; echo "vms=${VMS:-0}"
    echo "runner_pid=${RPID:-}"; echo "runner_start="; echo "batch_start=${B_T0[${BATCH:-_}]:-}"
    echo "sub=${B_SUB[${BATCH:-_}]:-}"; echo "role=remote"; echo "rmode=ssh"; echo "rstate=${RSTATE_REL:-}"
    echo "box=${BOX_ADDR:-}"; echo "rolling=$ROLLING"
    echo "batches=$(IFS=,; echo "${ACTIVE[*]}")"; echo "rstates=$(IFS=,; echo "${rss[*]}")"
    echo "runners=${#RUNNERS[@]}"; echo "used=${USED:-0}"
    echo "updated=$(epoch)"
  } > "$tmp" 2>/dev/null && mv -f "$tmp" "$STATE_FILE"
}
push_state() {
  if [ "$DRY" = 1 ]; then ctl_read && check_ctl; return 0; fi
  VMS=$USED
  write_state
  local content out b touch=""
  content=$(cat "$STATE_FILE")
  for b in "${ACTIVE[@]}"; do touch+="[ -d 'claims/$b' ] && touch 'claims/$b/heartbeat'
"; done
  if out=$(T_exec "cd '$QR' || exit 1
mkdir -p workers
cat > 'workers/$MACHINE.state.tmp' <<'CUA22STATE'
$content
CUA22STATE
mv 'workers/$MACHINE.state.tmp' 'workers/$MACHINE.state'
$touch
$(ctl_dump_script)"); then
    ctl_parse <<<"$out"; CTL_FAILS=0
  else
    CTL_FAILS=$((CTL_FAILS + 1))
    [ $CTL_FAILS = 1 ] && warn "queue host unreachable; keeping last known ctl (local overrides in $LR/ctl are honoured)"
  fi
  check_ctl
}
ctl_val() {
  local v=${CTL[$1]:-}
  if [ "$CTL_FAILS" -gt 0 ] && [ -f "$LR/ctl/$1" ]; then v=$(head -c 200 "$LR/ctl/$1" | tr -d '\n '); fi
  printf '%s' "$v"
}
check_ctl() {
  local n; n=$(ctl_val "${MACHINE}_drain")
  if [ "$NONCE_INIT" = 0 ]; then LAST_NONCE=$n; NONCE_INIT=1
  elif [ "$n" != "$LAST_NONCE" ]; then LAST_NONCE=$n; DRAIN_REQ=1; log "drain requested via ctl/${MACHINE}_drain"; fi
  [ -n "$(ctl_val stop)" ] && EXIT_REQ=1
  return 0
}
set_phase() { PHASE=$1; [ "$DRY" = 1 ] || write_state; }

on_usr1() { DRAIN_REQ=1; }
on_term() { SIGCOUNT=$((SIGCOUNT + 1)); EXIT_REQ=1; DRAIN_REQ=1; log "signal received (#$SIGCOUNT): draining all batches and exiting"; }
trap on_usr1 USR1
trap on_term TERM INT HUP

stop_runners() {  # stop_runners KEY...: by pid file on the box, in parallel
  local k s=""
  [ $# -gt 0 ] || return 0
  for k in "$@"; do s+="bash \"\$HOME/$BOX_ORCH_REL/lib/remote_ctl.sh\" stop $(printf '%q' "${R_RS[$k]}") $GRACE >/dev/null 2>&1 &
"; done
  H_TIMEOUT=$((GRACE + 60)) H_exec "$s wait; echo stopped" >/dev/null 2>&1 \
    || warn "could not stop runner(s) on the box (unreachable?); they are stopped at the next BOX-RECOVER"
}
forget_batch() {  # forget_batch B: drop a batch and its runners from the bookkeeping
  local b=$1 k
  for k in $(runners_of "$b"); do arr_del RUNNERS "$k"; done
  arr_del ACTIVE "$b"
}
emergency_cleanup() {  # EXIT trap / fatal paths: never leave VMs or claims behind
  local b
  [ ${#RUNNERS[@]} -gt 0 ] && stop_runners "${RUNNERS[@]}"
  if [ ${#ACTIVE[@]} -gt 0 ]; then
    remove_labeled "$LABEL_BASE"
    sync_all_remote || warn "final pull failed; results stay on the box (pulled at the next recovery)"
    for b in "${ACTIVE[@]}"; do q_release "$b" && q_event "RELEASE $b (worker exiting)"; done
  fi
  ACTIVE=(); RUNNERS=(); USED=0
}
on_exit() {
  local rc=$?
  trap - EXIT TERM INT HUP USR1
  [ "$DRY" = 1 ] && { rm -rf "$WORK"; exit "$rc"; }
  emergency_cleanup
  VMS=0; USED=0; PHASE=exited; push_state >/dev/null 2>&1
  q_event "worker exit rc=$rc pid=$WORKER_PID"
  exit "$rc"
}
trap on_exit EXIT

# ---------------------------------------------------------------------------- VM count policy (remote role: no memwatch)
WANT=0
desired_vms() {
  local v; v=$(ctl_val "${MACHINE}_vms"); v=${v:-$DEFAULT_CTL}
  case $v in
    exit) WANT=exit ;;
    auto) WANT=$DEFAULT_CTL ;;
    *[!0-9]*) warn "bad value '$v' in ctl/${MACHINE}_vms; treating as 0 (parked)"; WANT=0 ;;
    *) WANT=$v ;;
  esac
}

# ---------------------------------------------------------------------------- readiness (as worker.sh, remote role)
vllm_ready() {
  [ "$VLLM_CHECK" = 1 ] || return 0
  local out
  out=$(H_TIMEOUT=40 H_exec "curl -sf --max-time 10 '$VLLM_URL/models'" 2>/dev/null) || { VLLM_WHY="endpoint $VLLM_URL not answering on the box (tunnel down?)"; return 1; }
  grep -Eq "\"id\": ?\"$PRESET\"" <<<"$out" && return 0
  VLLM_WHY="endpoint serves [$(grep -Eo '"id": ?"[^"]*"' <<<"$out" | grep -v modelperm | sed 's/"id": *//; s/"//g' | head -4 | tr '\n' ' ')], not '$PRESET'"
  return 1
}
box_recover() {   # first contact, or the box is back after a preemption / outage (no batch is active here)
  log "box '$MACHINE' ($BOX_ADDR): recovering (sync code, stop this machine's leftover runners by pid file, remove leftover labelled containers, pull unsynced results)"
  box_sync_code || { warn "could not sync the orchestration scripts to the box"; return 1; }
  r_stop_machine_runners "$GRACE" || warn "stopping leftover runners on the box failed"
  remove_labeled "$LABEL_BASE"
  [ "$REMOVED" -gt 0 ] && log "removed $REMOVED leftover container(s) on the box"
  box_pull_finished 0 || warn "pull of leftover results failed (they stay on the box)"
  H_exec "rm -rf \"\$HOME/$BOX_RUN_REL/feed/$MACHINE.\"*" >/dev/null 2>&1
  q_event "BOX-RECOVER removed_containers=$REMOVED"
  BOX_NEEDS_RECOVER=0
  return 0
}
probe_why() {     # prints why the box cannot take a new runner (empty = fine); rc 1 = box does not answer
  local out why="" gb
  out=$(box_probe 2>/dev/null) || return 1
  grep -q 'docker=ok' <<<"$out" || why="docker not usable on the box"
  grep -q 'kvm=ok' <<<"$out" || why="$why; /dev/kvm missing or not writable"
  grep -q 'rsync=ok' <<<"$out" || why="$why; rsync missing on the box"
  gb=$(sed -n 's/^disk_gb=//p' <<<"$out"); [ -n "$gb" ] && [ "$gb" -lt "${CUA22_BOX_MIN_DISK_GB:-8}" ] && why="$why; only ${gb} GB free on the box"
  grep -q 'orch=missing' <<<"$out" && BOX_NEEDS_RECOVER=1
  printf '%s' "${why#; }"
}

# ---------------------------------------------------------------------------- polling the box
poll_box() {      # one round trip: runner states, envs, feeds, containers. 0 = fresh numbers, 1 = box did not answer
  local items=() k b out rc line key kv now dt
  for b in "${ACTIVE[@]}"; do
    [ "${B_FEED[$b]:-0}" = 1 ] && items+=("feed:$b=$(r_feed_rel "$b")")
    items+=("batch:$b")
  done
  for k in "${RUNNERS[@]}"; do items+=("rs:$k=${R_RS[$k]}=$(r_feed_rel "${R_B[$k]}")=r${R_K[$k]}"); done
  [ "$FOREIGN_GUARD" = 1 ] && items+=(foreign)
  now=$(epoch); LAST_POLL=$now
  out=$(H_TIMEOUT=45 H_exec "DOCKER=$(printf '%q' "$BOX_DOCKER") bash \"\$HOME/$BOX_ORCH_REL/lib/rolling_box.sh\" status $(printf '%q ' "$LABEL_BASE" "${items[@]}")" 2>/dev/null); rc=$?
  if [ "$rc" -ne 0 ] || ! grep -q '^C ' <<<"$out"; then
    [ -z "$UNREACH_SINCE" ] && { UNREACH_SINCE=$now; [ ${#ACTIVE[@]} -gt 0 ] && warn "box '$MACHINE' stopped answering (active batches [${ACTIVE[*]}] keep their claims for ${BOX_DOWN_SECS}s)"; }
    [ ${#ACTIVE[@]} -gt 0 ] && [ $(( now - UNREACH_SINCE )) -ge "$BOX_DOWN_SECS" ] && BOX_LOST=1
    return 1
  fi
  [ -n "$UNREACH_SINCE" ] && { log "box '$MACHINE' answers again after $(( now - UNREACH_SINCE ))s"; UNREACH_SINCE=""; }
  dt=$(( LAST_POLL_OK > 0 ? now - LAST_POLL_OK : 0 )); [ "$dt" -gt 120 ] && dt=120
  LAST_POLL_OK=$now
  CONT=0
  while IFS= read -r line; do
    set -- $line
    case $1 in
      C) CONT=${2#running=}; [ "$CONT" = "?" ] && CONT=999 ;;
      X) FOREIGN=${2#foreign=} ;;
      F) B_FEEDTOT[$2]=${3#total=}; B_TAKEN[$2]=${4#taken=} ;;
      B) B_RUNNING[$2]=${3#running=} ;;
      R) key=$2; shift 2
         for kv in "$@"; do
           case $kv in
             st=*) R_ST[$key]=${kv#st=} ;; rc=*) R_RC[$key]=${kv#rc=} ;;
             pid=*) [ "${kv#pid=}" != - ] && R_PID[$key]=${kv#pid=} ;;
             envs=*) R_ENVS[$key]=${kv#envs=} ;; envs_age=*) R_ENVSAGE[$key]=${kv#envs_age=} ;;
             feed=*) R_FEEDOK[$key]=${kv#feed=} ;; took=*) R_TOOK[$key]=${kv#took=} ;;
           esac
         done ;;
    esac
  done <<<"$out"
  # live slots per runner: 0 when gone; the reported env count when fresh; else its full size
  local sum=0 n
  declare -A per=()
  for k in "${RUNNERS[@]}"; do
    case ${R_ST[$k]:-starting} in
      exited|dead) n=0 ;;
      *) n=${R_VMS[$k]}
         if [ "${R_ENVS[$k]:--}" != - ] && [ "${R_ENVSAGE[$k]:-999}" -le "$ENVS_STALE" ] && [ "${R_ENVS[$k]}" -le "$n" ]; then n=${R_ENVS[$k]}; fi ;;
    esac
    R_LIVE[$k]=$n; sum=$((sum + n)); per[${R_B[$k]}]=$(( ${per[${R_B[$k]}]:-0} + n ))
    [ "${R_FEEDOK[$k]:-0}" = 1 ] && [ "$ROLLING_VERIFIED" = 0 ] && [ "$ROLLING" = 1 ] && {
      ROLLING_VERIFIED=1; log "rolling: runner $k reports the feed runner (feed.started); overlapping runners enabled"; }
  done
  for b in "${ACTIVE[@]}"; do
    n=${per[$b]:-0}
    B_VMSECS[$b]=$(( ${B_VMSECS[$b]:-0} + n * dt ))
    [ "$n" -gt "${B_PEAK[$b]:-0}" ] && B_PEAK[$b]=$n
  done
  USED=$sum; [ "$CONT" -gt "$USED" ] && USED=$CONT
  return 0
}
feed_left() { echo $(( ${B_FEEDTOT[$1]:-${B_NTODO[$1]:-0}} - ${B_TAKEN[$1]:-0} )); }
eff_left() {      # tasks of batch B that no env will pick up: feed left minus the envs of young runners (still booting)
  local b=$1 left k now; now=$(epoch); left=$(feed_left "$b")
  for k in $(runners_of "$b"); do
    [ $(( now - ${R_T0[$k]} )) -lt "$BOOT_GRACE" ] && [ "${R_TOOK[$k]:-0}" -lt "${R_LIVE[$k]:-0}" ] && left=$(( left - (${R_LIVE[$k]} - ${R_TOOK[$k]:-0}) ))
  done
  echo $(( left < 0 ? 0 : left ))
}

# ---------------------------------------------------------------------------- batch life cycle
prepare_batch() { # prepare_batch B: fetch + opts + filter. 0 = ready (B_NTODO set), 10 = nothing left (done written), 1 = failed
  local b=$1 line rc fin_pre total tcd opts_extra=()
  mkdir -p "$WORK" "$LR/logs"
  if ! q_fetch "queue/$b.json" "$WORK/$b.json" || ! python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$WORK/$b.json" 2>/dev/null; then
    warn "could not fetch batch $b; releasing the claim"; q_release "$b"; return 1
  fi
  T_exec "cat '$QR/queue/$b.opts.json' 2>/dev/null" > "$WORK/$b.opts.json" 2>/dev/null || true
  [ -s "$WORK/$b.opts.json" ] || echo '{}' > "$WORK/$b.opts.json"
  B_SUB[$b]=$(python3 "$ORCH_LIB/orch.py" opt-get "$WORK/$b.opts.json" result_subdir --default "")
  B_MODEL[$b]=$(python3 "$ORCH_LIB/orch.py" opt-get "$WORK/$b.opts.json" model --default "$PRESET")
  python3 "$ORCH_LIB/orch.py" opt-get "$WORK/$b.opts.json" extra_args > "$WORK/$b.extra"
  tcd=$(python3 "$ORCH_LIB/orch.py" opt-get "$WORK/$b.opts.json" task_config_dir --default "")
  [ -z "$tcd" ] && tcd=$(T_exec "head -1 '$QR/ctl/task_config_dir' 2>/dev/null")
  B_TCFG[$b]=""
  if [ -n "$tcd" ]; then   # one box dir per task-config tree: batches of different trees may run side by side
    if r_sync_tasks "$tcd"; then B_TCFG[$b]=$R_TCFG_REL
    else warn "batch $b: could not sync the task configs $tcd to the box; releasing the claim"; q_release "$b"; q_event "TASKCFG-FAIL $b"; return 1; fi
  fi
  T_exec "cd '$QR/results' 2>/dev/null && find . -name result.txt; true" > "$WORK/$b.finished" 2>/dev/null
  line=$(python3 "$ORCH_LIB/orch.py" filter-batch --batch "$WORK/$b.json" --finished "$WORK/$b.finished" \
         --preset "${B_MODEL[$b]}" --sub "${B_SUB[$b]}" --out "$WORK/$b.todo.json"); rc=$?
  fin_pre=$(sed -n 's/.*finished=\([0-9]*\).*/\1/p' <<<"$line"); total=$(sed -n 's/.*total=\([0-9]*\).*/\1/p' <<<"$line")
  B_PRE[$b]=${fin_pre:-0}; B_TOTAL[$b]=${total:-0}; B_NTODO[$b]=$(sed -n 's/^todo=\([0-9]*\).*/\1/p' <<<"$line")
  B_LINE=$line
  if [ "$rc" = 10 ]; then
    log "batch $b: all $total tasks already have results; marking done"
    q_done "$b" "rc=0 status=ok machine=$MACHINE vms=0 ts=$(now_ts) secs=0 tasks=$total finished=$total missing=0 note=already_finished"
    return 10
  fi
  return 0
}

launch_runner() { # launch_runner B VMS: start runner k+1 of batch B on the box (the first one also creates the feed)
  local b=$1 vms=$2 k key rs feed res_rel cfg out todo tasks x extra=() first=0
  load_host || return 1
  k=$(( ${B_NRUN[$b]:-0} + 1 )); key="$b.r$k"; rs=$(r_rstate_rel "$b" "$k"); feed=$(r_feed_rel "$b")
  [ "$k" = 1 ] && first=1
  res_rel=$BOX_RUN_REL/results${B_SUB[$b]:+/${B_SUB[$b]}}
  mapfile -t extra < "$WORK/$b.extra"
  todo=$(cat "$WORK/$b.todo.json")
  tasks=$(python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print(json.dumps([[d,e] for d,es in m.items() for e in es]))" "$WORK/$b.todo.json")
  cfg=$({
    printf 'export CUA22_CONTAINER_LABELS=%q\n' "$LABEL_BASE,cua22.worker=$WORKER_ID,cua22.batch=$b,cua22.runner=r$k"
    printf 'export PYTHONPATH="$HOME/%s/lib/pysite"\n' "$BOX_ORCH_REL"
    printf 'export OPENAI_BASE_URL=%q OPENAI_API_KEY=local OSWORLD_DOCKER_USER_NET=1\n' "$VLLM_URL"
    printf 'export OSWORLD_DIR="$HOME/%s/OSWorld" PYTHON=../.venv/bin/python\n' "$BOX_VMHOST_REL"
    [ "$BOX_DOCKER" != docker ] && printf 'export DOCKER=%q\n' "$BOX_DOCKER"
    if [ "${B_FEED[$b]:-0}" = 1 ]; then
      printf 'export RUNNER_PY="$HOME/%s/lib/feed_runner.py" CUA22_FEED_DIR="$HOME/%s" CUA22_RSTATE_DIR="$SD" CUA22_RUNNER_ID=r%s\n' "$BOX_ORCH_REL" "$feed" "$k"
      printf 'export CUA22_FEED_TARGET=%q\n' "${CUA22_FEED_TARGET:-scripts/python/run_multienv_holo.py}"
    fi
    printf 'RUNNER=%s\n' "$(sed 's/"/\\"/g; s/^/"/; s/$/"/' <<<"$BOX_RUNNER")"
    printf 'PRESET=%q VMS=%q\n' "$PRESET" "$vms"
    printf 'TODO="$SD/todo.json"\n'
    printf 'RESDIR="$HOME/%s"\n' "$res_rel"
    printf 'EXTRA=('; for x in "${EXTRA[@]}" "${extra[@]}"; do printf '%q ' "$x"; done; printf ')\n'
    [ -n "${B_TCFG[$b]}" ] && printf 'EXTRA+=(--test_config_base_dir "$HOME/%s")\n' "${B_TCFG[$b]}"
  })
  R_B[$key]=$b; R_K[$key]=$k; R_VMS[$key]=$vms; R_RS[$key]=$rs; R_PID[$key]=""; R_T0[$key]=$(epoch)
  R_ST[$key]=starting; R_RC[$key]=-; R_ENVS[$key]=-; R_FEEDOK[$key]=0; R_TOOK[$key]=0; R_LIVE[$key]=$vms
  B_NRUN[$b]=$k; RUNNERS+=("$key"); USED=$((USED + vms))
  write_state                                   # on record BEFORE anything starts on the box (drain.sh needs it)
  echo "=== $(now_ts) worker pid $$ batch $b runner r$k vms=$vms sub='${B_SUB[$b]}' feed=${B_FEED[$b]:-0} extra=(${EXTRA[*]:-} ${extra[*]:-})" >> "$LR/logs/${MACHINE}_${b}.log"
  out=$(H_TIMEOUT=60 H_exec "SD=\"\$HOME/$rs\"
rm -rf \"\$SD\"; mkdir -p \"\$SD\" \"\$HOME/$res_rel\" || exit 3
if [ $first = 1 ] && [ ${B_FEED[$b]:-0} = 1 ]; then
  F=\"\$HOME/$feed\"; rm -rf \"\$F\"; mkdir -p \"\$F/taken\" || exit 3
  cat > \"\$F/tasks.json\" <<'CUA22TASKS'
$tasks
CUA22TASKS
  echo ${B_NTODO[$b]} > \"\$F/total\"
fi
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
else echo FAILED; head -5 \"\$SD/wrapper.out\"; fi") || out="SSH-FAILED"
  case $out in
    LAUNCHED*) set -- $out; R_PID[$key]=$2; R_ST[$key]=alive ;;
    EXITED*) R_ST[$key]=exited; R_RC[$key]=${out#EXITED } ;;
    *) warn "batch $b: runner r$k did not start on the box: $out"
       arr_del RUNNERS "$key"; USED=$((USED - vms)); B_NRUN[$b]=$((k - 1)); BOX_NEEDS_RECOVER=1
       NEXT_START=$(( $(epoch) + POLL ))
       q_event "LAUNCH-FAIL $b runner=r$k"; return 1 ;;
  esac
  log "batch $b: runner r$k ${R_PID[$key]:+pid ${R_PID[$key]} }on $MACHINE, $vms VM(s)$([ "${B_FEED[$b]:-0}" = 1 ] && echo ' (feed)'); slots in use now ~$USED"
  q_event "RUN $b vms=$vms runner=r$k runner_pid=${R_PID[$key]:-?} active=[${ACTIVE[*]}]$([ "$k" = 1 ] && echo " ${B_LINE:-}")"
  return 0
}

claim_and_start() {  # claim the next batch and start its first runner with up to FREE VMs. 0 = started something
  local free=$1 todo b claimed="" rc n
  todo=$(q_unclaimed) || { warn "cannot list the queue (queue host unreachable?); retrying"; return 1; }
  if [ -z "$todo" ]; then QUEUE_EMPTY=1; return 1; fi
  QUEUE_EMPTY=0
  for b in $todo; do
    set_phase claiming
    if q_claim "$b" "$MACHINE $(now_ts) vms=$free pid=$WORKER_PID"; then claimed=$b; break; fi
  done
  [ -z "$claimed" ] && return 1
  b=$claimed
  ACTIVE+=("$b"); N_CLAIMED=$((N_CLAIMED + 1))
  B_T0[$b]=$(epoch); B_NRUN[$b]=0; B_VMSECS[$b]=0; B_PEAK[$b]=0; B_LABEL[$b]=0; B_RC[$b]=0; B_TAKEN[$b]=0
  B_FEED[$b]=$ROLLING; B_LINE=""
  write_state
  q_event "CLAIM $b vms=$free active=[${ACTIVE[*]}]"
  log "claimed $b for up to $free VM(s)$([ ${#ACTIVE[@]} -gt 1 ] && echo " (overlapping [${ACTIVE[*]}])")"
  prepare_batch "$b"; rc=$?
  if [ "$rc" != 0 ]; then
    forget_batch "$b"
    [ "$rc" = 10 ] && N_DONE=$((N_DONE + 1))
    return 1
  fi
  B_FEEDTOT[$b]=${B_NTODO[$b]}
  n=$free; [ "${B_NTODO[$b]:-0}" -ge 1 ] && [ "$n" -gt "${B_NTODO[$b]}" ] && { log "batch $b: only ${B_NTODO[$b]} task(s) left, using ${B_NTODO[$b]} VM(s)"; n=${B_NTODO[$b]}; }
  if ! launch_runner "$b" "$n"; then
    warn "batch $b: could not start the runner on the box; releasing the claim"
    q_release "$b"; forget_batch "$b"; return 1
  fi
  return 0
}

check_labels() {  # once per batch, ~2 min in: did the sitecustomize shim label this batch's containers?
  local b=$1
  if [ "${B_RUNNING[$b]:-0}" -gt 0 ]; then B_LABEL[$b]=1; log "label check ok: ${B_RUNNING[$b]} labelled container(s) of batch $b"
  elif [ "$FOREIGN" -gt "${FOREIGN0:-0}" ]; then
    B_LABEL[$b]=2
    warn "LABEL CHECK FAILED: new OSWorld container(s) appeared but none carries $LABEL_BASE,cua22.batch=$b -- the PYTHONPATH shim did not apply. drain.sh/worker cleanup cannot find these containers."
    q_event "LABEL-MISSING $b (foreign containers ${FOREIGN0:-0} -> $FOREIGN, none labelled)"
  fi
}

runner_exited() { # runner_exited KEY: bookkeeping + crash detection for a runner whose rc file appeared
  local k=$1 b=${R_B[$1]} rc=${R_RC[$1]} secs left
  secs=$(( $(epoch) - ${R_T0[$k]} )); left=$(feed_left "$b")
  arr_del RUNNERS "$k"
  H_TIMEOUT=60 H_exec "cat \"\$HOME/${R_RS[$k]}/runner.log\" 2>/dev/null" > "$LR/logs/${MACHINE}_${b}$([ "${R_K[$k]}" != 1 ] && echo ".r${R_K[$k]}").remote.log" 2>/dev/null
  [ "$rc" != 0 ] && [ "$rc" != - ] && [ "${B_RC[$b]:-0}" = 0 ] && B_RC[$b]=$rc
  log "batch $b: runner r${R_K[$k]} exited rc=$rc after ${secs}s, took ${R_TOOK[$k]:-?} task(s); feed left $left"
  q_event "RUNNER-EXIT $b runner=r${R_K[$k]} rc=$rc secs=$secs took=${R_TOOK[$k]:-?} left=$left"
  # feed batches: a quick exit without taking a task while the feed still has tasks is a crash (a classic batch is judged
  # by finish_batch, as in worker.sh)
  if [ "${B_FEED[$b]:-0}" = 1 ] && [ "$secs" -lt "$MIN_CRASH_SECS" ] && [ "${R_TOOK[$k]:-0}" = 0 ] && [ "$left" -gt 0 ]; then
    CRASHES=$((CRASHES + 1)); NEXT_START=$(( $(epoch) + CRASHES * ${CUA22_CRASH_NAP_UNIT:-60} ))
    warn "batch $b: runner r${R_K[$k]} exited rc=$rc after ${secs}s without taking a task (crash #$CRASHES). See $LR/logs/${MACHINE}_${b}*.remote.log"
    q_event "CRASH $b runner=r${R_K[$k]} rc=$rc secs=$secs (#$CRASHES)"
    if [ "$(n_runners_of "$b")" = 0 ] && [ "${B_TAKEN[$b]:-0}" = 0 ]; then   # the batch never got going: give it back (as worker.sh)
      remove_labeled "$LABEL_BASE,cua22.batch=$b"
      q_release "$b"; q_event "RELEASE $b after crash"; forget_batch "$b"
    fi
    if [ "$CRASHES" -ge 3 ]; then warn "3 consecutive crashes: no new runners; this worker stops (fix the cause, then restart)"; EXIT_REQ=1; EXIT_RC=5; fi
  elif [ "${R_TOOK[$k]:-0}" -gt 0 ]; then CRASHES=0; fi
}

finish_batch() {  # finish_batch B: all its runners are gone; pull, count, done/<b>
  local b=$1 secs fin_line fin missing status new rec i vavg rc
  secs=$(( $(epoch) - ${B_T0[$b]} ))
  remove_labeled "$LABEL_BASE,cua22.batch=$b"; [ "$REMOVED" -gt 0 ] && warn "batch $b: removed $REMOVED leftover container(s)"
  set_phase syncing
  for i in 1 2 3; do r_pull_batch "$WORK/$b.json" "${B_SUB[$b]}" "${B_MODEL[$b]}" 0 && break; warn "pull of batch $b failed (attempt $i/3)"; sleep $((i * 5)); [ "$i" = 3 ] && i=fail; done
  if [ "$i" = fail ]; then
    warn "final pull of batch $b failed 3x; keeping the claim (stale) -- results are safe on the box. Fix the box, then 'finalize.sh $RUN --release-stale 60'."
    q_event "SYNC-FAIL $b"; forget_batch "$b"; EXIT_REQ=1; return 1
  fi
  fin_line=$(python3 "$ORCH_LIB/orch.py" count-done --batch "$WORK/$b.json" --results "$LOCAL_RES" --preset "${B_MODEL[$b]}" --sub "${B_SUB[$b]}")
  fin=$(sed -n 's/.*finished=\([0-9]*\).*/\1/p' <<<"$fin_line")
  missing=$(( ${B_TOTAL[$b]} - fin )); new=$(( fin - ${B_PRE[$b]} ))
  rc=${B_RC[$b]:-0}
  status=ok; [ "$missing" -gt 0 ] && status=partial; [ "$rc" != 0 ] && status=rc$rc
  if [ "$new" -le 0 ] && [ "$missing" -gt 0 ] && [ "$secs" -lt "$MIN_CRASH_SECS" ]; then
    CRASHES=$((CRASHES + 1)); NEXT_START=$(( $(epoch) + CRASHES * ${CUA22_CRASH_NAP_UNIT:-60} ))
    warn "batch $b: runner(s) exited rc=$rc after ${secs}s without finishing anything (crash #$CRASHES); releasing the claim instead of marking it done. See $LR/logs/${MACHINE}_${b}*.log"
    q_release "$b"; q_event "CRASH $b rc=$rc secs=$secs (#$CRASHES)"; forget_batch "$b"
    if [ "$CRASHES" -ge 3 ]; then warn "3 consecutive crashes: stopping this worker (fix the cause, then restart)"; EXIT_REQ=1; EXIT_RC=5; fi
    return 1
  fi
  vavg=$(awk -v v="${B_VMSECS[$b]:-0}" -v s="$secs" 'BEGIN{ printf "%.1f", (s > 0 ? v / s : 0) }')
  rec="rc=$rc status=$status machine=$MACHINE vms=$vavg ts=$(now_ts) secs=$secs tasks=${B_TOTAL[$b]} finished=$fin missing=$missing new=$new worker=$WORKER_PID mode=rolling runners=${B_NRUN[$b]} peak_vms=${B_PEAK[$b]:-0} vm_secs=${B_VMSECS[$b]:-0}"
  for i in 1 2 3 4 5 6; do q_done "$b" "$rec" && break; warn "writing done/$b failed (attempt $i)"; sleep 20; done
  q_event "DONE $b $rec"
  log "batch $b finished: $rec"
  [ "$new" -gt 0 ] && CRASHES=0
  H_exec "rm -rf \"\$HOME/$(r_feed_rel "$b")\"" >/dev/null 2>&1
  forget_batch "$b"; N_DONE=$((N_DONE + 1))
  [ ${#ACTIVE[@]} -gt 0 ] && set_phase running || set_phase idle
  push_state
}

drain_all() {     # release everything NOW: stop all runners, remove our containers, keep finished tasks
  local why=$1 b
  log "DRAIN ($why): releasing [${ACTIVE[*]}] (finished tasks are kept)"
  set_phase draining; push_state
  stop_runners "${RUNNERS[@]}"
  remove_labeled "$LABEL_BASE"; log "removed $REMOVED container(s)"
  sync_all_remote || warn "final pull failed; results stay on the box"
  for b in "${ACTIVE[@]}"; do
    q_release "$b" || warn "could not release claim $b on the queue host! (finalize.sh --release-stale will)"
    q_event "DRAIN $b released vms=$USED removed_containers=$REMOVED"
  done
  ACTIVE=(); RUNNERS=(); USED=0; VMS=0; DRAIN_REQ=0
  set_phase idle; push_state
}

box_lost_all() {  # preempted / unreachable too long / runner vanished: give every batch back
  local b
  warn "BOX LOST with [${ACTIVE[*]}] active ($([ "$BOX_LOST" = 2 ] && echo 'a runner vanished without exit code; box rebooted?' || echo "unreachable for ${BOX_DOWN_SECS}s; Spot preemption?")): releasing the claims"
  if [ "$BOX_LOST" = 2 ]; then stop_runners "${RUNNERS[@]}"; remove_labeled "$LABEL_BASE"; sync_all_remote || true; fi
  for b in "${ACTIVE[@]}"; do
    q_release "$b" || warn "could not release claim $b!"
    q_event "BOX-LOST $b reason=$BOX_LOST secs_unreachable=$([ -n "$UNREACH_SINCE" ] && echo $(( $(epoch) - UNREACH_SINCE )) || echo 0)"
  done
  ACTIVE=(); RUNNERS=(); USED=0; VMS=0; BOX_NEEDS_RECOVER=1; BOX_LOST=0; UNREACH_SINCE=""
  set_phase box_down; push_state
}

# ---------------------------------------------------------------------------- main
log "worker $WORKER_ID: role=remote run=$RUN preset=$PRESET queue=$QR cap=$CAP mode=$([ "$ROLLING" = 1 ] && echo rolling || echo "classic ($ROLLING_WHY)")${VMS_ARG:+ start-vms=$VMS_ARG}"
if [ -n "$VMS_ARG" ] && [ "$DRY" = 0 ]; then ctl_set "${MACHINE}_vms" "$VMS_ARG" >/dev/null || true; fi
[ -z "$VMS_ARG" ] && log "VM count comes from ctl/${MACHINE}_vms (default $DEFAULT_CTL)"
if [ "$DRY" = 1 ]; then
  push_state; desired_vms
  vllm_ready && vg=ok || vg="NOT ready: $VLLM_WHY"
  log "[dry-run] box probe: $(box_probe 2>&1 | tr '\n' ' ')"
  log "[dry-run] gates: model=$vg; foreign OSWorld containers=$(count_foreign 2>/dev/null || echo '?'); ctl=$WANT"
  todo=$(q_unclaimed); log "[dry-run] next batch would be $(head -1 <<<"$todo") (unclaimed: $(grep -c . <<<"$todo")); mode $([ "$ROLLING" = 1 ] && echo rolling || echo classic)"
  exit 0
fi
push_state
q_event "worker start pid=$WORKER_PID preset=$PRESET role=remote mode=$([ "$ROLLING" = 1 ] && echo rolling || echo classic)"
last_idle_log=0; last_beat=0; last_sync=$(epoch); waited=0; QUEUE_EMPTY=0; FOREIGN0=0; NEXT_CLAIM_TRY=0; LAST_WANT=0
while :; do
  now=$(epoch)
  if [ $(( now - last_beat )) -ge "$HEARTBEAT_EVERY" ]; then last_beat=$now; push_state; fi
  # ---- drain / signal
  if [ "$DRAIN_REQ" = 1 ]; then
    if [ ${#ACTIVE[@]} -gt 0 ]; then drain_all "ctl/signal"; fi
    DRAIN_REQ=0
  fi
  [ "$EXIT_REQ" = 1 ] && [ ${#ACTIVE[@]} -eq 0 ] && break
  # ---- the box: poll while something is active
  if [ ${#ACTIVE[@]} -gt 0 ]; then
    if [ $(( now - LAST_POLL )) -ge "$BOX_POLL" ]; then
      if poll_box; then
        for k in "${RUNNERS[@]}"; do
          case ${R_ST[$k]} in
            exited) runner_exited "$k" ;;
            dead) BOX_LOST=2 ;;
            starting) [ $(( now - ${R_T0[$k]} )) -gt 120 ] && BOX_LOST=2 ;;   # wrapper never came up / vanished
          esac
          if [ "$ROLLING" = 1 ] && [ "$ROLLING_VERIFIED" = 0 ] && [ "${R_FEEDOK[$k]:-0}" = 0 ] && [ $(( now - ${R_T0[$k]} )) -gt "${CUA22_FEED_VERIFY_SECS:-120}" ]; then
            ROLLING=0; ROLLING_WHY="runner $k did not report feed.started within ${CUA22_FEED_VERIFY_SECS:-120}s (run_cua22_agent.sh did not run lib/feed_runner.py?)"
            warn "rolling disabled for this worker: $ROLLING_WHY; the running batch finishes as a classic batch, then one batch at a time"
            q_event "ROLLING-OFF $ROLLING_WHY"
            for b in "${ACTIVE[@]}"; do B_FEED[$b]=0; done
          fi
        done
      fi
      if [ "$BOX_LOST" != 0 ]; then box_lost_all; continue; fi
      if [ -n "$UNREACH_SINCE" ]; then nap "$TICK"; continue; fi      # no fresh numbers: start nothing
      for b in "${ACTIVE[@]}"; do
        [ "${B_LABEL[$b]:-0}" = 0 ] && [ $(( now - ${B_T0[$b]} )) -ge "${CUA22_LABEL_CHECK_SECS:-120}" ] && check_labels "$b"
      done
      VMS=$USED
    fi
    if [ $(( now - last_sync )) -ge "$SYNC_EVERY" ]; then
      last_sync=$now; box_pull_finished "${CUA22_SYNC_MIN_AGE:-30}" || warn "mid-run pull failed (will retry)"
    fi
  else
    USED=0; VMS=0
  fi
  # ---- what is wanted
  desired_vms; want=$WANT; stopping=0
  [ "$want" = exit ] && stopping=1
  [ "$EXIT_REQ" = 1 ] && stopping=1
  [ "$ONCE" = 1 ] && [ "$N_CLAIMED" -ge 1 ] && stopping=1
  [ "$MAX_BATCHES" -gt 0 ] && [ "$N_CLAIMED" -ge "$MAX_BATCHES" ] && stopping=1
  [ "$want" = exit ] && want=0
  [ "$want" -gt 0 ] && LAST_WANT=$want
  # ---- batches whose runners are all gone: done when nothing is left to hand out (or no more runners will come)
  for b in "${ACTIVE[@]}"; do
    [ "$(n_runners_of "$b")" = 0 ] || continue
    if [ "${B_FEED[$b]:-0}" = 0 ] || [ "$(feed_left "$b")" -le 0 ] || [ "$ROLLING" = 0 ] || [ "$EXIT_RC" = 5 ]; then
      finish_batch "$b"
    fi
  done
  if [ ${#ACTIVE[@]} -eq 0 ]; then
    [ "$stopping" = 1 ] && { [ "$WANT" = exit ] && log "ctl says exit"; break; }
    if [ "$want" = 0 ]; then
      [ "$PHASE" != parked ] && log "parked (ctl/${MACHINE}_vms=0): no VMs, no claims. Resume with: ctl.sh $RUN $MACHINE <N>"
      VMS=0; set_phase parked; nap "$POLL"; continue
    fi
  fi
  # ---- VM slots: ctl (park / exit: the claimed batches finish with the last count), machine cap, foreign containers
  fill=$want; [ "$fill" = 0 ] && fill=${LAST_WANT:-0}
  if [ "$fill" -gt "$CAP" ]; then
    [ "${capwarn:-}" != "$fill" ] && warn "ctl/${MACHINE}_vms=$fill exceeds the machine cap $CAP; using $CAP"; capwarn=$fill; fill=$CAP
  fi
  if [ "$FOREIGN_GUARD" = 1 ] && [ "$FOREIGN" -gt 0 ] && [ $((CAP - FOREIGN)) -lt "$fill" ]; then
    fill=$((CAP - FOREIGN)); [ $(( now - last_idle_log )) -ge 300 ] && { log "$FOREIGN foreign OSWorld container(s) on the box: limiting to $fill VM(s)"; last_idle_log=$now; }
  fi
  [ "$fill" -lt 0 ] && fill=0
  free=$(( fill - USED ))
  started=0
  if [ ${#ACTIVE[@]} -gt 0 ]; then
    if [ "$free" -ge 1 ] && [ "$ROLLING" = 1 ] && [ "$ROLLING_VERIFIED" = 1 ] && [ "$now" -ge "$NEXT_START" ] \
       && [ ${#RUNNERS[@]} -lt "$MAX_RUNNERS" ] && [ $(( now - LAST_POLL_OK )) -le $(( 2 * BOX_POLL + 5 )) ]; then
      # (a) another runner for the oldest batch that still has tasks to hand out
      for b in "${ACTIVE[@]}"; do
        n=$(eff_left "$b"); [ "$n" -ge 1 ] || continue
        [ "$n" -gt "$free" ] && n=$free
        launch_runner "$b" "$n" && { started=1; free=$((free - n)); }
        break
      done
      # (b) else the next batch, early (never while parked / exiting; at most every --poll s when it does not work out)
      if [ "$started" = 0 ] && [ "$free" -ge 1 ] && [ "$stopping" = 0 ] && [ "$want" -gt 0 ] \
         && [ ${#ACTIVE[@]} -lt "$MAX_ACTIVE" ] && [ "$now" -ge "$NEXT_CLAIM_TRY" ]; then
        NEXT_CLAIM_TRY=$(( now + POLL ))
        if why=$(probe_why) && [ -z "$why" ] && [ "$BOX_NEEDS_RECOVER" = 0 ] && vllm_ready; then
          claim_and_start "$free" && { started=1; NEXT_CLAIM_TRY=0; }
        fi
      fi
    fi
    [ "$started" = 1 ] && { LAST_POLL=0; continue; }      # re-poll at once
    [ "$PHASE" != running ] && set_phase running
    nap "$TICK"; continue
  fi
  want=$fill
  # ---- nothing active: gates, then claim (as worker.sh)
  [ "$stopping" = 1 ] && break
  if [ "$now" -lt "$NEXT_START" ]; then set_phase idle; nap "$TICK"; continue; fi
  if why=$(probe_why); then
    if [ -n "$why" ]; then
      [ $(( now - last_idle_log )) -ge 60 ] && { log "box not usable: $why"; last_idle_log=$now; }
      set_phase waiting_box; nap "$POLL"; continue
    fi
  else
    [ "$PHASE" != box_down ] && log "box '$MACHINE' ($BOX_ADDR) does not answer; no claim is held, waiting for it to come back"
    BOX_NEEDS_RECOVER=1; VMS=0; set_phase box_down; nap "$POLL"; continue
  fi
  if [ "$BOX_NEEDS_RECOVER" = 1 ]; then box_recover || { set_phase waiting_box; nap "$POLL"; continue; }; fi
  if ! vllm_ready; then
    [ $(( now - last_idle_log )) -ge 60 ] && { log "waiting for the model: $VLLM_WHY"; last_idle_log=$now; }
    set_phase waiting_vllm; waited=$(( waited + POLL )); [ "$waited" -ge "$VLLM_MAX_WAIT" ] && { warn "model not served for ${VLLM_MAX_WAIT}s; giving up"; EXIT_RC=3; break; }
    nap "$POLL"; continue
  fi
  waited=0
  if [ "$FOREIGN_GUARD" = 1 ]; then
    FOREIGN=$(count_foreign 2>/dev/null || echo 0); FOREIGN0=$FOREIGN
    if [ "$FOREIGN" -ge "$CAP" ]; then
      [ $(( now - last_idle_log )) -ge 60 ] && { log "machine busy: $FOREIGN foreign OSWorld container(s); waiting"; last_idle_log=$now; }
      set_phase waiting_machine; nap "$POLL"; continue
    fi
    [ "$FOREIGN" -gt 0 ] && [ $((CAP - FOREIGN)) -lt "$want" ] && { want=$((CAP - FOREIGN)); log "$FOREIGN foreign OSWorld container(s) present: limiting to $want VM(s)"; }
  fi
  USED=0
  if claim_and_start "$want"; then LAST_POLL=0; LAST_POLL_OK=$(epoch); continue; fi
  if [ "$QUEUE_EMPTY" = 1 ]; then
    if [ "$DAEMON" = 1 ]; then set_phase idle; nap "$POLL"; continue; fi
    log "queue empty (nothing unclaimed)"; break
  fi
  nap 5
done
log "worker exiting (batches claimed: $N_CLAIMED, done: $N_DONE)"
exit "$EXIT_RC"
