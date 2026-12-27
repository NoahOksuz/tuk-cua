#!/usr/bin/env bash
# Memory/swap sampler, same line format as the tmux `memwatch` window the director runs
# ("HH:MM:SS avail_MB=.. disk_free_GB=.. si=.. so=.."), one line per ~60 s. Started by worker_server.sh only when no
# fresh memwatch log exists.   Usage: memwatch.sh LOGFILE [PARENT_PID]
# The worker kills it by PID on exit; it also stops by itself when PARENT_PID is gone (e.g. after a kill -9 of the worker).
LOG=${1:?log file}; PARENT=${2:-}
mkdir -p "$(dirname "$LOG")"
while [ -z "$PARENT" ] || kill -0 "$PARENT" 2>/dev/null; do
  echo "$(date +%T) avail_MB=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) disk_free_GB=$(df -BG --output=avail / | tail -1 | tr -d ' G') $(vmstat "${MEMWATCH_SECS:-60}" 2 | tail -1 | awk '{print "si="$7" so="$8}')" >> "$LOG"
done
