#!/usr/bin/env bash
# ctl.sh <run> show
# ctl.sh <run> <machine> <N|auto|0|exit>   desired VM count of that machine's worker, read at its NEXT batch boundary
#                                          (0 = park: finish nothing new, hold no claim; auto = memwatch rule, server only;
#                                           exit = the worker exits at the boundary)
# ctl.sh <run> stop | unstop               every worker exits at its next batch boundary / clear that flag
# ctl.sh <run> <machine> save <tag>        GPU jobs that park a machine's VMs for a model load (2026-12-04): remember the
# ctl.sh <run> <machine> restore <tag>     current value under <tag> before parking (ctl_saved/<machine>_vms.<tag>), and
#                                          restore puts it back afterwards ONLY if the machine is still parked (0); a value
#                                          someone else set meanwhile is kept, and a machine that was already parked stays
#                                          parked (a blind "ctl ... 4" re-opened the server's parked worker at 00:57 on Dec 4).
# Writes runs/<run>/ctl/<machine>_vms on the queue host (from the laptop over ssh). To act on the running batch now use drain.sh.
set -u
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/common.sh"
[ $# -ge 2 ] || { sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
RUN=$1; WHAT=$2; VAL=${3:-}
ROLE=$(detect_role); setup_paths "$ROLE" "$RUN"
T_exec "test -d '$QR'" || die "run '$RUN' not found at $QR"
case $WHAT in
  show) ctl_read || die "cannot read ctl"; for k in $(printf '%s\n' "${!CTL[@]}" | sort); do printf '%-18s %s\n' "$k" "${CTL[$k]}"; done ;;
  stop) ctl_set stop "$(now_ts)"; q_event "ctl stop" ;;
  unstop) T_exec "rm -f '$QR/ctl/stop'"; rm -f "$LR/ctl/stop"; q_event "ctl unstop" ;;
  *)
    [ -n "$VAL" ] || { ctl_read || die "cannot read ctl"; echo "${WHAT}_vms = ${CTL[${WHAT}_vms]:-<unset>}"; exit 0; }
    if [ "$VAL" = save ] || [ "$VAL" = restore ]; then
      TAG=${4:-}; [[ $TAG =~ ^[A-Za-z0-9_.-]+$ ]] || die "$VAL needs a tag ([A-Za-z0-9_.-])" 2
      SF="$QR/ctl_saved/${WHAT}_vms.$TAG"
      ctl_read || die "cannot read ctl"; cur=${CTL[${WHAT}_vms]:-<unset>}
      if [ "$VAL" = save ]; then
        if T_exec "test -f '$SF'"; then log "${WHAT}_vms already saved under '$TAG' ($(T_exec "head -1 '$SF'")); kept"; exit 0; fi
        T_exec "mkdir -p '$QR/ctl_saved' && printf '%s\n' '$cur' > '$SF'" || die "cannot write $SF"
        q_event "ctl ${WHAT}_vms=$cur saved by $TAG"; log "saved ${WHAT}_vms=$cur under '$TAG'"
      else
        T_exec "test -f '$SF'" || { log "nothing saved under '$TAG': ${WHAT}_vms left at $cur"; exit 0; }
        saved=$(T_exec "head -1 '$SF'")
        if [ "$cur" != 0 ]; then log "${WHAT}_vms is $cur, not 0 (changed since the park): left as is (saved was $saved)"
        elif [ "$saved" = "<unset>" ]; then T_exec "rm -f '$QR/ctl/${WHAT}_vms'"; rm -f "$LR/ctl/${WHAT}_vms"
          q_event "ctl ${WHAT}_vms restored to <unset> by $TAG"; log "${WHAT}_vms restored to <unset> (worker default)"
        else ctl_set "${WHAT}_vms" "$saved" && q_event "ctl ${WHAT}_vms=$saved restored by $TAG" && log "${WHAT}_vms restored to $saved"; fi
        T_exec "rm -f '$SF'"
      fi
      exit 0
    fi
    case $VAL in auto|exit|[0-9]|[0-9][0-9]) ;; *) die "value must be N, auto or exit" 2 ;; esac
    ctl_set "${WHAT}_vms" "$VAL" && q_event "ctl ${WHAT}_vms=$VAL" && log "ctl/${WHAT}_vms = $VAL (applied at ${WHAT}'s next batch boundary; drain.sh acts now)" ;;
esac
