# shellcheck shell=bash
# Helpers of the rolling-claims worker (lib/worker_rolling.sh, entry worker_remote_v2.sh; 2026-12-05). Sourced AFTER
# common.sh, by the worker and by drain.sh (dead/stuck rolling worker). A rolling worker can hold several batches at once
# (the tail of one + the start of the next) and several runners per batch, all on one box; its state file carries
#   rolling=1  batches=<b1,b2,..>  rstates=<rstate_rel,..>   next to the usual single-batch fields (batch= is the oldest
# active batch, rstate= its first runner) that drain.sh / status.sh read.

# box-side paths of a rolling batch / runner (relative to the box's $HOME)
r_feed_rel()   { printf '%s' "$BOX_RUN_REL/feed/$MACHINE.$1"; }                  # r_feed_rel BATCH
r_rstate_rel() { if [ "$2" = 1 ]; then printf '%s' "$BOX_RUN_REL/rstate/$MACHINE.$1"   # r_rstate_rel BATCH K (runner 1 keeps
                 else printf '%s' "$BOX_RUN_REL/rstate/$MACHINE.$1.r$2"; fi; }    # the classic name; old tools find it)

# r_sync_tasks DIR: copy a task-config tree to the box under taskcfg_r/<md5 of its server path>/ (sets R_TCFG_REL).
# worker.sh keeps one taskcfg/ per run and rsyncs it with --delete at every batch: fine one batch at a time, but a
# rolling worker may run batches of two different trees at once.
r_sync_tasks() {
  local dir=${1%/} h
  load_host || return 1
  [ -d "$dir" ] || { warn "task config dir '$dir' does not exist on this host"; return 1; }
  h=$(printf '%s' "$dir" | md5sum | cut -c1-12)
  R_TCFG_REL=$BOX_RUN_REL/taskcfg_r/$h
  H_exec "mkdir -p \"\$HOME/$R_TCFG_REL\"" >/dev/null || return 1
  timeout 600 rsync -a --delete --timeout=120 -e "$BSSH_STR" "$dir/" "${BOX_PREFIX}$R_TCFG_REL/" >/dev/null
}

# r_stop_machine_runners: stop every runner of THIS machine (rstate/<machine>.*) of the run on the box, by pid file
# (remote_ctl.sh stop: SIGTERM, SIGKILL for survivors, pid + start time checked). Other aliases on the box are not touched.
r_stop_machine_runners() {
  local grace=${1:-60}
  load_host || return 1
  H_TIMEOUT=$((grace + 60)) H_exec "for d in \"\$HOME/$BOX_RUN_REL/rstate/$MACHINE.\"*/; do
  [ -d \"\$d\" ] || continue; d=\${d%/}
  bash \"\$HOME/$BOX_ORCH_REL/lib/remote_ctl.sh\" stop \"\${d#\$HOME/}\" $grace >/dev/null 2>&1 &
done; wait; echo stopped" >/dev/null 2>&1
}

# r_pull_batch BATCH_JSON SUB MODEL AGE: pull the finished task dirs of ONE batch (result.txt older than AGE s; 0 = all)
# that the server does not have yet. Used when a batch ends while other batches still run on the box: their task dirs
# may be half written, so the age-0 pull of a finished batch must not touch them.
r_pull_batch() {
  local bj=$1 sub=$2 model=$3 age=$4 cand list have rc=0 d
  load_host || return 1
  cand=$(python3 - "$bj" "$sub" "$model" <<'PY'
import json, sys
b = json.load(open(sys.argv[1])); sub = sys.argv[2].strip("/"); model = sys.argv[3]
pre = (sub + "/" if sub else "") + "pyautogui/screenshot/" + model + "/"
for d, ids in b.items():
    for i in ids:
        print(f"{pre}{d}/{i}/")
PY
) || return 1
  [ -n "$cand" ] || return 0
  have=$(H_exec "cd \"\$HOME/$BOX_RUN_REL/results\" 2>/dev/null || exit 0
now=\$(date +%s)
while IFS= read -r d; do [ -f \"\$d/result.txt\" ] || continue
  [ \"$age\" = 0 ] || [ \$(( now - \$(stat -c %Y \"\$d/result.txt\") )) -ge $age ] || continue; printf '%s\n' \"\$d\"; done <<'CUA22LIST'
$cand
CUA22LIST") || return 1
  list=$(mktemp "${TMPDIR:-/tmp}/cua22pullb.XXXXXX")
  while IFS= read -r d; do
    [ -n "$d" ] && [ ! -f "$QR/results/${d}result.txt" ] && printf '%s\n' "$d"
  done <<<"$have" > "$list"
  if [ -s "$list" ]; then
    mkdir -p "$QR/results"
    timeout 1800 rsync -a -r --files-from="$list" --timeout=120 -e "$BSSH_STR" "${BOX_PREFIX}$BOX_RUN_REL/results/" "$QR/results/" >/dev/null 2>&1 || rc=$?
  fi
  rm -f "$list"; return $rc
}

# rolling_orphan_cleanup: drain.sh's clean-up for a rolling worker that is dead or stuck (its state file says rolling=1).
# Same contract as orphan_cleanup in common.sh, for every batch/runner the worker held: stop all runners of this machine
# on the box by pid file, remove this run+machine's labelled containers, pull finished results, release every claim that
# is still ours (recorded batches + any claim whose owner line names the worker's pid).
rolling_orphan_cleanup() {
  local bs wp held b owner
  bs=$(state_get batches | tr ',' ' '); wp=$(state_get worker_pid)
  [ -n "$wp" ] && held=$(T_exec "for f in '$QR'/claims/*/owner; do [ -f \"\$f\" ] && grep -q ' pid=$wp\$' \"\$f\" && basename \"\$(dirname \"\$f\")\"; done; true" 2>/dev/null)
  bs=$(printf '%s\n' $bs ${held:-} | sed '/^$/d' | sort -u | tr '\n' ' ')
  log "rolling worker state: batches [${bs% }], runners [$(state_get rstates)]"
  if [ "${RMODE:-local}" = ssh ]; then
    load_host
    if H_ping; then
      r_stop_machine_runners 60 && log "stopped the runners of $MACHINE on the box (pid files)"
      remove_labeled "$LABEL_BASE"; log "removed $REMOVED container(s) labelled $LABEL_BASE on the box"
      sync_all_remote || warn "pull from the box failed; unsynced results stay on the box and are pulled at the next recovery"
    else
      warn "box '$MACHINE' is unreachable: its runners/containers cannot be stopped from here; the worker removes them (BOX-RECOVER) when the box answers again"
    fi
  fi
  for b in $bs; do
    owner=$(T_exec "cat '$QR/claims/$b/owner' 2>/dev/null")
    case $owner in
      "$MACHINE "*) q_release "$b" && log "released claim $b"; q_event "DRAIN(orphan) released $b" ;;
      *) log "claim $b is not ours any more (owner: ${owner:-none}); not touching it" ;;
    esac
  done
  PHASE=drained BATCH="" RPID="" RSTART="" RSTATE_REL=""; write_state
}
