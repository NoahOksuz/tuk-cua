#!/usr/bin/env bash
# Runs ON THE BOX (called through ssh by lib/worker_rolling.sh, the rolling-claims worker). Paths are relative to $HOME.
#   rolling_box.sh status LABELS [feed:<b>=<feed_rel>]... [batch:<b>]... [rs:<key>=<rstate_rel>=<feed_rel>=<rid>]... [foreign]
# One line per item, in one round trip:
#   C running=<n>                           running containers carrying all LABELS (this run + machine), "?" = docker failed
#   F <b> total=<n> taken=<n>               batch feed: tasks in it / handed out so far
#   B <b> running=<n>                       running containers of that batch (label check)
#   R <key> st=<alive|starting|exited|dead> rc=<rc|-> pid=<pid|-> envs=<n|-> envs_age=<s|-> feed=<0|1> took=<n>
#   X foreign=<n>                           OSWorld containers on the box that are not ours (not labelled cua22.managed=1)
# Read-only. Never matches processes by command line ("alive" = runner.pid + start time, as in remote_ctl.sh).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
D=${DOCKER:-docker}
cmd=${1:-}; shift
case $cmd in
  status)
    labels=$1; shift
    args=(); IFS=',' read -ra L <<<"$labels"; for l in "${L[@]}"; do args+=(--filter "label=$l"); done
    if out=$(timeout 30 "$D" ps -q "${args[@]}" 2>/dev/null); then echo "C running=$(sed '/^$/d' <<<"$out" | wc -l)"
    else echo "C running=?"; fi
    now=$(date +%s)
    for a in "$@"; do
      case $a in
        feed:*)
          a=${a#feed:}; b=${a%%=*}; f=$HOME/${a#*=}
          tot=$(cat "$f/total" 2>/dev/null); tot=${tot:-0}
          tk=$(find "$f/taken" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)
          echo "F $b total=$tot taken=$tk" ;;
        batch:*)
          b=${a#batch:}
          n=$(timeout 30 "$D" ps -q "${args[@]}" --filter "label=cua22.batch=$b" 2>/dev/null | sed '/^$/d' | wc -l)
          echo "B $b running=$n" ;;
        rs:*)
          IFS='=' read -r key rel frel rid <<<"${a#rs:}"
          sd=$HOME/$rel; st=dead; rc=-; pid=-
          if [ -s "$sd/rc" ]; then st=exited; rc=$(cat "$sd/rc")
          elif [ -s "$sd/runner.pid" ]; then
            read -r p s < "$sd/runner.pid"; pid=$p
            if is_alive "$p" "$s"; then st=alive
            else sleep 1; if [ -s "$sd/rc" ]; then st=exited; rc=$(cat "$sd/rc"); fi; fi
          elif [ -s "$sd/wrapper.pid" ]; then
            read -r p s < "$sd/wrapper.pid"; is_alive "$p" "$s" && st=starting
          elif [ -d "$sd" ] && [ $(( now - $(stat -c %Y "$sd") )) -lt 60 ]; then st=starting   # wrapper not up yet
          fi
          envs=-; age=-
          if [ -s "$sd/envs" ]; then read -r envs t < "$sd/envs"; age=$(( now - ${t:-0} )); fi
          fo=0; [ -f "$sd/feed.started" ] && fo=1
          took=$(cat "$HOME/$frel"/taken/*/by 2>/dev/null | awk -v r="$rid" '$1 == r' | wc -l)
          echo "R $key st=$st rc=$rc pid=$pid envs=$envs envs_age=$age feed=$fo took=$took" ;;
        foreign)
          all=$(timeout 30 "$D" ps -q --filter "ancestor=happysixd/osworld-docker" 2>/dev/null | sort)
          mine=$(timeout 30 "$D" ps -q --filter "label=cua22.managed=1" 2>/dev/null | sort)
          echo "X foreign=$(comm -23 <(printf '%s\n' "$all" | sed '/^$/d') <(printf '%s\n' "$mine" | sed '/^$/d') | wc -l)" ;;
      esac
    done ;;
  *) echo "usage: rolling_box.sh status LABELS ITEMS..." >&2; exit 2 ;;
esac
