#!/usr/bin/env bash
# Runs ON THE BOX (called through ssh by the server-side worker). Paths are relative to $HOME.
#   remote_ctl.sh alive <statedir>          -> "alive <pid>" | "starting" | "exited <rc>" | "dead" (runner gone, no rc: reboot/kill -9)
#   remote_ctl.sh stop <statedir> [grace]   -> stops the runner tree BY PID (SIGTERM, then SIGKILL for survivors; pid + start
#                                              time verified), then the wrapper; prints "stopped"
#   remote_ctl.sh stop-all <rstate-root> [grace]   -> same for every <root>/*/ (BOX-RECOVER after a preemption)
# Never matches on command lines.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
cmd=${1:-}; shift
stop_one() {  # stop_one SD GRACE
  local sd=$1 grace=${2:-60} p s
  if [ -s "$sd/runner.pid" ]; then
    read -r p s < "$sd/runner.pid"
    is_alive "$p" "$s" && kill_tree "$p" "$s" "$grace"
  fi
  if [ -s "$sd/wrapper.pid" ]; then
    read -r p s < "$sd/wrapper.pid"
    if is_alive "$p" "$s"; then kill -TERM "$p" 2>/dev/null; sleep 1; is_alive "$p" "$s" && kill -KILL "$p" 2>/dev/null; fi
  fi
  [ -s "$sd/rc" ] || echo 143 > "$sd/rc"        # a stopped batch has an exit code, so a later `alive` says exited, not dead
}
case $cmd in
  alive)
    sd="$HOME/$1"
    if [ -s "$sd/rc" ]; then echo "exited $(cat "$sd/rc")"; exit 0; fi
    if [ -s "$sd/runner.pid" ]; then
      read -r p s < "$sd/runner.pid"
      if is_alive "$p" "$s"; then echo "alive $p"; exit 0; fi
      sleep 1
      if [ -s "$sd/rc" ]; then echo "exited $(cat "$sd/rc")"; else echo dead; fi
      exit 0
    fi
    if [ -s "$sd/wrapper.pid" ]; then read -r p s < "$sd/wrapper.pid"; is_alive "$p" "$s" && { echo starting; exit 0; }; fi
    echo dead ;;
  stop) stop_one "$HOME/$1" "${2:-60}"; echo stopped ;;
  stop-all)
    for d in "$HOME/$1"/*/; do [ -d "$d" ] && stop_one "${d%/}" "${2:-60}"; done; echo stopped ;;
  *) echo "usage: remote_ctl.sh alive|stop|stop-all ..." >&2; exit 2 ;;
esac
