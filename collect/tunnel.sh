#!/usr/bin/env bash
# tunnel.sh <host> [start|stop|status]      (default: start, runs in the foreground: put it in a tmux window)
#
# Persistent REVERSE tunnel server -> box: the box sees a server vLLM at 127.0.0.1:18080 (like the laptop does),
#   ssh -N -R 127.0.0.1:18080:127.0.0.1:18082 <box>     (defaults; CUA22_TUNNEL_RPORT / CUA22_TUNNEL_TARGET override them:
#   student: TARGET=127.0.0.1:18081; teacher: RPORT=18082 TARGET=127.0.0.1:18082; never 8000-9300 on a VM host)
# so the box never needs a login or key on the server. An autossh-style supervisor loop:
#   * restarts ssh when it exits (ExitOnForwardFailure, ServerAlive 15 s x 3 detect dead links),
#   * health check every 20 s THROUGH the tunnel (curl on the box to 127.0.0.1:18080); 3 failures -> restart,
#     but only while the server's own vLLM answers (a vLLM restart is not a tunnel fault),
#   * a stale listener left on the box by a dead connection (sshd child of ours) is freed by explicit PID,
#   * box unreachable (Spot preemption) -> waits and reconnects when it answers again (the IP can be updated live in
#     ~/.cua22/hosts.conf, it is re-read on every attempt).
# State: ~/.cua22/tunnel_<host>.{pid,state,log}.  `stop` kills the supervisor and its ssh by PID. Never matches command lines.
set -u
source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/lib/common.sh"
HOST=${1:-}; ACTION=${2:-start}
[ -n "$HOST" ] || { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
BOX_NAME=$HOST; RUN=_
RPORT=${CUA22_TUNNEL_RPORT:-18080}; LTARGET=${CUA22_TUNNEL_TARGET:-127.0.0.1:18082}
CHECK_EVERY=${CUA22_TUNNEL_CHECK_EVERY:-20}; MAXFAIL=${CUA22_TUNNEL_MAXFAIL:-3}
SD=$HOME/.cua22; mkdir -p "$SD"
PIDF=$SD/tunnel_$HOST.pid; STATEF=$SD/tunnel_$HOST.state; LOGF=$SD/tunnel_$HOST.log
tlog() { local m; m="[$(date +%F_%T)] tunnel $HOST: $*"; echo "$m"; echo "$m" >> "$LOGF"; }
tstate() { printf 'ts=%s status=%s fails=%s restarts=%s ssh_pid=%s\n' "$(epoch)" "$1" "${FAILS:-0}" "${RESTARTS:-0}" "${TPID:-}" > "$STATEF.tmp" && mv "$STATEF.tmp" "$STATEF"; }

stop_tunnel() {
  local p s
  [ -s "$PIDF" ] || { echo "no tunnel supervisor recorded for $HOST"; return 0; }
  read -r p s < "$PIDF"
  if is_alive "$p" "$s"; then
    kill -TERM "$p"; for _ in $(seq 1 20); do is_alive "$p" "$s" || break; sleep 0.5; done
    is_alive "$p" "$s" && kill -KILL "$p"
    echo "stopped tunnel supervisor pid $p"
  else echo "tunnel supervisor pid $p is not running"; fi
  rm -f "$PIDF"
}
free_remote_port() {   # a dead connection can leave its sshd child listening on the box: kill THAT pid (verified sshd, our user)
  H_TIMEOUT=30 H_exec "me=\$(id -un)
for pid in \$(ss -Hltnp \"sport = :$RPORT\" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u); do
  c=\$(ps -o comm= -p \$pid 2>/dev/null); u=\$(ps -o user= -p \$pid 2>/dev/null)
  case \$c in sshd|sshd-session) [ \"\$u\" = \"\$me\" ] && { echo \"freeing port $RPORT: kill \$pid (\$c)\"; kill \$pid; } ;; esac
done; true" 2>&1 | while IFS= read -r l; do tlog "$l"; done
}
health_ok() {
  H_TIMEOUT=30 H_exec "${CUA22_TUNNEL_HEALTH_CMD:-curl -sf --max-time 8 http://127.0.0.1:$RPORT/v1/models >/dev/null}" >/dev/null 2>&1
}
local_vllm_ok() { [ -n "${CUA22_TUNNEL_NO_LOCAL_CHECK:-}" ] || curl -sf --max-time 5 "http://$LTARGET/v1/models" >/dev/null 2>&1; }

case $ACTION in
  stop) stop_tunnel; exit 0 ;;
  status)
    if [ -s "$PIDF" ]; then read -r p s < "$PIDF"; is_alive "$p" "$s" && echo "supervisor pid $p running" || echo "supervisor pid $p NOT running"; else echo "no supervisor recorded"; fi
    cat "$STATEF" 2>/dev/null; exit 0 ;;
  start) ;;
  *) echo "usage: tunnel.sh <host> [start|stop|status]" >&2; exit 2 ;;
esac

exec 7> "$SD/tunnel_$HOST.lock"
flock -n 7 || die "a tunnel supervisor for '$HOST' is already running (see: tunnel.sh $HOST status)" 4
echo "$$ $(proc_start $$)" > "$PIDF"
TPID=""; FAILS=0; RESTARTS=0
cleanup() { trap - EXIT TERM INT HUP; [ -n "$TPID" ] && is_alive "$TPID" && kill -TERM "$TPID" 2>/dev/null; tstate stopped; rm -f "$PIDF"; tlog "supervisor exiting"; exit 0; }
trap cleanup EXIT TERM INT HUP
tlog "supervisor pid $$ starting: box 127.0.0.1:$RPORT -> server $LTARGET"
last_down_log=0; quick_fails=0
while :; do
  if ! load_host; then tstate no_host; sleep 15; continue; fi
  if ! H_ping; then
    [ $(( $(epoch) - last_down_log )) -ge 120 ] && { tlog "box $BOX_ADDR does not answer (preempted/stopped?); waiting"; last_down_log=$(epoch); }
    FAILS=0; tstate box_down; sleep 15; continue
  fi
  started=$(epoch)
  "${BSSH_NOMUX[@]}" -N -o ExitOnForwardFailure=yes -R "127.0.0.1:$RPORT:$LTARGET" "$BOX_USER@$BOX_ADDR" >> "$LOGF" 2>&1 7>&- &
  TPID=$!; RESTARTS=$((RESTARTS + 1)); FAILS=0
  tlog "ssh -N started (pid $TPID, start #$RESTARTS) -> $BOX_USER@$BOX_ADDR"
  sleep "${CUA22_TUNNEL_SETTLE:-3}"
  if ! is_alive "$TPID"; then
    quick_fails=$((quick_fails + 1)); tlog "ssh exited at once (remote port $RPORT busy / auth?); freeing a stale listener"; free_remote_port
    TPID=""; tstate retrying; sleep $(( quick_fails > 5 ? 30 : 5 )); continue
  fi
  quick_fails=0; tstate up
  while is_alive "$TPID"; do
    sleep "$CHECK_EVERY"
    is_alive "$TPID" || break
    if ! local_vllm_ok; then FAILS=0; tstate vllm_down; continue; fi
    if health_ok; then FAILS=0; tstate up
    else
      FAILS=$((FAILS + 1)); tlog "health check failed ($FAILS/$MAXFAIL)"; tstate degraded
      if [ "$FAILS" -ge "$MAXFAIL" ]; then tlog "restarting the tunnel"; kill -TERM "$TPID" 2>/dev/null; sleep 1; is_alive "$TPID" && kill -KILL "$TPID" 2>/dev/null; break; fi
    fi
  done
  wait "$TPID" 2>/dev/null; tlog "ssh -N pid $TPID ended"; TPID=""
  [ $(( $(epoch) - started )) -lt 10 ] && sleep 5
  sleep 2
done
