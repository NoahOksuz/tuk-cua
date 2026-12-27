#!/usr/bin/env bash
# Runs ON THE BOX, detached (setsid nohup remote_run.sh <statedir>), started by worker.sh's box_launch.
# Runs the OSWorld runner described by <statedir>/cfg.sh as a child, records "pid starttime" in runner.pid and the exit
# code in rc (written last, atomically). A SIGTERM to this wrapper is forwarded to the runner. SIGHUP is ignored: nothing
# that happens to an ssh connection can kill the batch.
SD=$1
trap '' HUP
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# shellcheck disable=SC1091
source "$SD/cfg.sh" || { echo 127 > "$SD/rc"; exit 127; }
echo "$$ $(proc_start $$)" > "$SD/wrapper.pid"
cd "$HOME" || true
RP=""
trap '[ -n "$RP" ] && kill -TERM "$RP" 2>/dev/null' TERM INT
"$RUNNER" "$PRESET" "$TODO" "$RESDIR" "$VMS" "${EXTRA[@]}" >> "$SD/runner.log" 2>&1 < /dev/null &
RP=$!
echo "$RP $(proc_start "$RP")" > "$SD/runner.pid.tmp" && mv "$SD/runner.pid.tmp" "$SD/runner.pid"
rc=0
while :; do wait "$RP"; rc=$?; kill -0 "$RP" 2>/dev/null || break; done
echo "$rc" > "$SD/rc.tmp" && mv "$SD/rc.tmp" "$SD/rc"
exit 0
