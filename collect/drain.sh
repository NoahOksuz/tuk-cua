#!/usr/bin/env bash
# drain.sh <run> <machine> [--vms N | --exit] [--wait SECS] [--no-wait] [--force]
#
# Release the batch <machine> is running RIGHT NOW, cleanly:
#   1. writes ctl/<machine>_vms (default 0 = park: the worker keeps running but holds no claim and no VM;
#      --vms N = continue with N VMs; --exit = the worker exits);
#   2. tells the worker to abort its batch: it stops the runner and all its descendants BY PID (SIGTERM, then SIGKILL
#      for the survivors, pid + start time verified), removes only the containers carrying THIS run+machine's labels,
#      rsyncs the finished results (laptop), and releases claims/<batch> + done/<batch> so any worker re-claims it;
#      tasks that already have result.txt are kept and are skipped when the batch is run again;
#   3. waits until the worker reports it is idle and no labelled container is left.
# Run it on the machine whose VMs you want gone (laptop: just `drain.sh <run> laptop`). From the server it can be
# aimed at the laptop (`drain.sh <run> laptop`): that writes ctl/laptop_drain and the laptop worker reacts within ~30 s.
# A box driven by a remote-role worker on the server (`drain.sh <run> gcp`, run on the server) is drained directly:
# the runner is stopped through its pid files on the box and its containers are removed by label (over ssh).
# If the worker process itself is dead or stuck (--force), the recorded runner/containers/claim are cleaned up directly
# from the worker's state file. Nothing here ever matches processes by command line.
#
# Resume afterwards:  ctl.sh <run> <machine> <N>     (a parked worker picks it up within --poll seconds)
set -u
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/common.sh"
[ $# -ge 2 ] || { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
RUN=$1; TARGET=$2; shift 2
NEWVMS=0; WAIT=240; DOWAIT=1; FORCE=0
while [ $# -gt 0 ]; do
  case $1 in
    --vms) NEWVMS=${2:?}; shift ;;
    --exit) NEWVMS=exit ;;
    --wait) WAIT=${2:?}; shift ;;
    --no-wait) DOWAIT=0 ;;
    --force) FORCE=1 ;;
    *) die "unknown option $1" 2 ;;
  esac
  shift
done
case $NEWVMS in exit|[0-9]|[0-9][0-9]) ;; *) die "--vms needs a number" 2 ;; esac
ROLE=$(detect_role); setup_paths "$ROLE" "$RUN"
# a worker for TARGET that runs on THIS host but drives a box over ssh (role remote, e.g. gcp): handle it as a local worker
if [ "$TARGET" != "$MACHINE" ] && [ -f "$LR/worker_${TARGET}.state" ] && grep -q '^rmode=ssh' "$LR/worker_${TARGET}.state"; then
  export CUA22_BOX_NAME=$TARGET CUA22_MACHINE=$TARGET
  ROLE=remote; setup_paths remote "$RUN"
fi
export DOCKER
# a rolling worker (worker_remote_v2.sh) may hold several batches and runners: its state file says rolling=1
cleanup_from_state() {
  if [ "$(state_get rolling)" = 1 ]; then source "$ORCH_LIB/rolling.sh"; rolling_orphan_cleanup; else orphan_cleanup; fi
}
T_exec "test -d '$QR'" || die "run '$RUN' not found at $QR (queue host unreachable?)"

# ------------------------------------------------------------------ target is another machine: ask via ctl
if [ "$TARGET" != "$MACHINE" ]; then
  ctl_set "${TARGET}_vms" "$NEWVMS" || die "could not write ctl on the queue host"
  ctl_set "${TARGET}_drain" "$(epoch)-$$" || die "could not write drain flag"
  q_event "DRAIN requested for $TARGET (vms=$NEWVMS) from $MACHINE"
  log "drain requested for '$TARGET' (ctl/${TARGET}_vms=$NEWVMS, ctl/${TARGET}_drain set); its worker polls every ~30 s."
  [ "$DOWAIT" = 0 ] && exit 0
  end=$(( $(epoch) + WAIT ))
  while [ "$(epoch)" -lt "$end" ]; do
    st=$(T_exec "cat '$QR/workers/$TARGET.state' 2>/dev/null")
    ph=$(sed -n 's/^phase=//p' <<<"$st"); b=$(sed -n 's/^batch=//p' <<<"$st"); up=$(sed -n 's/^updated=//p' <<<"$st")
    [ -n "$up" ] && [ $(( $(epoch) - up )) -gt 300 ] && { log "worker state is stale (${ph:-?}); the laptop worker is probably not running"; exit 0; }
    case $ph in idle|parked|exited|drained|waiting_*) [ -z "$b" ] && { log "'$TARGET' is now $ph, no batch held."; exit 0; } ;; esac
    log "waiting: $TARGET phase=${ph:-?} batch=${b:-none}"; sleep 10
  done
  warn "timed out waiting; check: status.sh $RUN"; exit 1
fi

# ------------------------------------------------------------------ target is this machine
log "draining $MACHINE for run $RUN (new ctl/${MACHINE}_vms=$NEWVMS)"
ctl_set "${MACHINE}_vms" "$NEWVMS" || warn "ctl written locally only ($LR/ctl); the worker honours it while the queue host is unreachable"
wpid=$(state_get worker_pid); wstart=$(state_get worker_start)
alive=0
if [ -n "$wpid" ] && is_alive "$wpid" "$wstart"; then alive=1; fi
if [ "$alive" = 1 ]; then
  log "worker pid $wpid is alive (phase=$(state_get phase), batch=$(state_get batch)); sending SIGUSR1"
  kill -USR1 "$wpid" 2>/dev/null
  if [ "$DOWAIT" = 1 ]; then
    end=$(( $(epoch) + WAIT ))
    while [ "$(epoch)" -lt "$end" ]; do
      is_alive "$wpid" "$wstart" || { log "worker exited"; break; }
      ph=$(state_get phase); b=$(state_get batch); rp=$(state_get runner_pid)
      case $ph in
        idle|parked|exited|drained|waiting_*|claiming) [ -z "$b" ] && [ -z "$rp" ] && break ;;
      esac
      sleep 2
    done
    ph=$(state_get phase); b=$(state_get batch)
    if is_alive "$wpid" "$wstart" && [ -n "$b" ]; then
      warn "worker still holds batch '$b' (phase=$ph) after ${WAIT}s"
      if [ "$FORCE" = 1 ]; then
        log "--force: stopping the worker by PID"; kill -TERM "$wpid" 2>/dev/null; sleep 20
        is_alive "$wpid" "$wstart" && kill -KILL "$wpid" 2>/dev/null
        cleanup_from_state
      else
        warn "re-run with --force to clean up from the state file"; exit 1
      fi
    fi
  fi
else
  log "no live worker for $RUN on $MACHINE (state file: ${STATE_FILE})"
  if [ -f "$STATE_FILE" ] || [ -n "$(containers_with "$LABEL_BASE")" ]; then
    log "cleaning up whatever it left behind"
    cleanup_from_state
  else
    log "nothing to clean"
  fi
fi
if [ "$RMODE" = ssh ] && ! H_ping; then
  warn "box '$MACHINE' is unreachable: its runner/containers could not be checked from here. The claim is released; the worker stops/removes them (BOX-RECOVER) as soon as the box answers."
  [ "$NEWVMS" = 0 ] && log "worker is parked. Resume with: ctl.sh $RUN $MACHINE <N>"
  exit 0
fi
left=$(containers_with "$LABEL_BASE" | wc -l)
log "done: $MACHINE phase=$(state_get phase) batch='$(state_get batch)' labelled containers left: $left"
[ "$left" = 0 ] || { warn "labelled containers remain: use drain.sh $RUN $MACHINE --force"; exit 1; }
[ "$NEWVMS" = 0 ] && log "worker is parked. Resume with: ctl.sh $RUN $MACHINE <N>"
exit 0
