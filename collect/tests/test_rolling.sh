#!/usr/bin/env bash
# Tests of the rolling-claims worker (worker_remote_v2.sh -> lib/worker_rolling.sh, lib/feed_runner.py, lib/rolling_box.sh)
# against the fake box (fake_box_ssh.sh), fake docker and a fake OSWorld runner module with the real module structure
# (tests/fake_holo_runner.py + fake_lrs.py, started through tests/fake_agent.sh like run_cua22_agent.sh does).
#   bash tests/test_rolling.sh [section]
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/harness.sh"
ONLY=${1:-}
want() { [ -z "$ONLY" ] || [[ $1 == *$ONLY* ]]; }
BOXRUNS=$FAKE_BOX_HOME/cua22/vmhost/runs
trap 'cleanup_bg; for f in "$T"/runs/*/worker_*.state; do p=$(state_of "$f" worker_pid); [ -n "$p" ] && kill -KILL "$p" 2>/dev/null; done 2>/dev/null; for f in "$BOXRUNS"/*/rstate/*/runner.pid "$BOXRUNS"/*/rstate/*/wrapper.pid; do [ -f "$f" ] && { read -r p s < "$f"; kill -KILL "$p" 2>/dev/null; }; done 2>/dev/null; [ -z "${KEEP:-}" ] && rm -rf "$T"' EXIT
echo "test tree: $T"
# the fake OSWorld on the box + the stand-in for cua22_scripts/run_cua22_agent.sh
OSW=$FAKE_BOX_HOME/cua22/vmhost/OSWorld
mkdir -p "$OSW/scripts/python"
cp "$HERE/fake_holo_runner.py" "$OSW/scripts/python/run_multienv_holo.py"; cp "$HERE/fake_lrs.py" "$OSW/lib_run_single_cua22.py"
export CUA22_BOX_RUNNER=$ORCH/tests/fake_agent.sh FAKE_FEED_TICK=0.3 CUA22_FEED_VERIFY_SECS=20 CUA22_BOOT_GRACE=3
export CUA22_HEARTBEAT_EVERY=2 CUA22_SYNC_EVERY=3 CUA22_SYNC_MIN_AGE=1
P=holo-3.1-4b
W="--no-vllm-check --poll 2"

n_done_events() { grep -c ' done ' "$1" 2>/dev/null; }
dup_done() { awk '$2=="done"{print $3"/"$4}' "$1" | sort | uniq -d | wc -l; }
n_wiped() { grep -c ' WIPED ' "$1" 2>/dev/null; }
max_conc() {   # max_conc LOG: max number of fake containers alive at once (boot ... rm events, exact order)
  awk '$2=="boot"{n++; if(n>m)m=n} $2=="rm"{n--} END{print m+0}' "$1"
}
claim_line() { grep -n "CLAIM $2 " "$CUA22_RUNS/$1/events.log" | head -1 | cut -d: -f1; }
done_line()  { grep -n " DONE $2 " "$CUA22_RUNS/$1/events.log" | head -1 | cut -d: -f1; }
n_gcp_containers() { "$DOCKER" ps -aq --filter label=cua22.machine=gcp | wc -l; }
st() { state_of "$CUA22_RUNS/$1/worker_gcp.state" "$2"; }
live_box_runners() {  # live runner pids recorded on the fake box for RUN
  local f p s n=0; for f in "$BOXRUNS/$1"/rstate/*/runner.pid; do [ -f "$f" ] || continue; read -r p s < "$f"; kill -0 "$p" 2>/dev/null && n=$((n + 1)); done; echo $n
}
unclaimed() { local n=0 f b; for f in "$CUA22_RUNS/$1"/queue/*.json; do b=$(basename "$f" .json); case $b in *.opts) continue ;; esac; [ -e "$CUA22_RUNS/$1/claims/$b" ] || n=$((n + 1)); done; echo $n; }
held_claims() { local n=0 d; for d in "$CUA22_RUNS/$1"/claims/*/; do [ -d "$d" ] || continue; [ -e "$CUA22_RUNS/$1/done/$(basename "$d")" ] || n=$((n + 1)); done; echo $n; }

# ---------------------------------------------------------------------------------------------------------------
if want hazard; then section "why a feed: two plain runners sharing a results dir empty each other's running task dirs"
  make_meta "$T/mh.json" 2; R0=$T/hazard_res; L=$T/hazard.log; : > "$L"
  python3 -c "import json; json.dump({'chrome': ['t01']}, open('$T/ha.json','w')); json.dump({'os': ['t02']}, open('$T/hb.json','w'))"
  ( cd "$OSW" && FAKE_EXEC_LOG=$L FAKE_SLOW_IDS=t01 FAKE_SLOW_SECS=3 python3 scripts/python/run_multienv_holo.py --model $P --test_all_meta_path "$T/ha.json" --result_dir "$R0" --num_envs 1 ) &
  sleep 1.5
  ( cd "$OSW" && FAKE_EXEC_LOG=$L python3 scripts/python/run_multienv_holo.py --model $P --test_all_meta_path "$T/hb.json" --result_dir "$R0" --num_envs 1 )
  wait
  eq "plain runner B wiped runner A's running task dir (the hazard is real and the test sees it)" 1 "$(n_wiped "$L")"
  : > "$L"; rm -rf "$R0"
  ( cd "$OSW" && FAKE_EXEC_LOG=$L FAKE_SLOW_IDS=t01 FAKE_SLOW_SECS=3 python3 scripts/python/run_multienv_holo.py --model $P --test_all_meta_path "$T/ha.json" --result_dir "$R0" --num_envs 1 ) &
  sleep 1.5
  mkdir -p "$T/hfeed/taken" "$T/hsd"; echo '[["os","t02"]]' > "$T/hfeed/tasks.json"
  ( cd "$OSW" && FAKE_EXEC_LOG=$L CUA22_FEED_DIR=$T/hfeed CUA22_RSTATE_DIR=$T/hsd CUA22_FEED_TICK=0.2 python3 "$ORCH/lib/feed_runner.py" --model $P --test_all_meta_path "$T/hb.json" --result_dir "$R0" --num_envs 1 )
  wait
  eq "feed runner B leaves runner A's running task dir alone" 0 "$(n_wiped "$L")"
  eq "both tasks done" 2 "$(n_done_events "$L")"
  check "feed runner wrote feed.started + envs" test -s "$T/hsd/feed.started" -a -s "$T/hsd/envs"
  eq "envs file ends at 0" 0 "$(awk '{print $1}' "$T/hsd/envs")"
  : > "$L"; rm -rf "$R0" "$T/hfeed"; mkdir -p "$T/hfeed/taken"; echo '[["os","t02"]]' > "$T/hfeed/tasks.json"
  mkdir -p "$R0/pyautogui/screenshot/$P/os/t02"; echo junk > "$R0/pyautogui/screenshot/$P/os/t02/traj.jsonl"
  ( cd "$OSW" && FAKE_EXEC_LOG=$L CUA22_FEED_DIR=$T/hfeed CUA22_RSTATE_DIR=$T/hsd CUA22_FEED_TICK=0.2 python3 "$ORCH/lib/feed_runner.py" --model $P --test_all_meta_path "$T/hb.json" --result_dir "$R0" --num_envs 1 )
  check "a stale partial dir is emptied when the feed hands the task out (old traj.jsonl gone)" test ! -e "$R0/pyautogui/screenshot/$P/os/t02/traj.jsonl"
  rm -rf "$R0" "$T/hfeed"; mkdir -p "$T/hfeed/taken"; : > "$L"
  python3 -c "import json; json.dump([['chrome','t%02d'%i] for i in range(1,9)], open('$T/hfeed/tasks.json','w'))"
  for r in 1 2; do
    ( cd "$OSW" && FAKE_EXEC_LOG=$L CUA22_FEED_DIR=$T/hfeed CUA22_RSTATE_DIR=$T/hsd CUA22_RUNNER_ID=r$r CUA22_FEED_TICK=0.2 python3 "$ORCH/lib/feed_runner.py" --model $P --test_all_meta_path "$T/ha.json" --result_dir "$R0" --num_envs $r ) &
  done; wait
  eq "two feed runners sharing one feed: no task twice, all 8 handed out" "0 8" "$(dup_done "$L") $(ls "$T/hfeed/taken" | wc -l)"
  eq "... and all 8 were done" 8 "$(n_done_events "$L")"
fi

# ---------------------------------------------------------------------------------------------------------------
if want basic; then section "rolling: the next batch starts in the slots the tail frees; per-batch opts; done/ + status"
  make_meta "$T/m24.json" 24
  S make_queue.sh ro1 "$T/m24.json" 6 --shuffle none > /dev/null 2>&1
  echo '{"extra_args": ["--flag_b001", "x"]}' > "$CUA22_RUNS/ro1/queue/b001.opts.json"
  echo '{"result_subdir": "s1"}' > "$CUA22_RUNS/ro1/queue/b002.opts.json"
  X=$T/ro1.exec; : > "$X"; : > "$T/ro1.args"
  # one slow task per batch makes a tail: 3 VMs, 6 tasks of 1 s + one of 6 s per batch
  CUA22_LABEL_CHECK_SECS=2 FAKE_EXEC_LOG=$X FAKE_LOG_ARGS=$T/ro1.args FAKE_SLOW_IDS=t02,t08,t14,t20 FAKE_SLOW_SECS=6 \
    R worker_remote_v2.sh ro1 $P 3 --host gcp $W -- --wflag 1 > "$T/ro1.log" 2>&1; eq "ro1: worker exit code" 0 $?
  eq "ro1: 24 results on the server" 24 "$(n_results ro1)"
  eq "ro1: every task done exactly once (24 done events, no duplicate)" "24 0" "$(n_done_events "$X") $(dup_done "$X")"
  eq "ro1: no running task dir was emptied" 0 "$(n_wiped "$X")"
  m=$(max_conc "$X"); [ "$m" -le 3 ]; eq "ro1: never more than 3 VMs at once (max $m)" 0 $?
  eq "ro1: 4 done/ lines, mode=rolling status=ok" 4 "$(grep -l 'status=ok.*mode=rolling' "$CUA22_RUNS"/ro1/done/* | wc -l)"
  grep -qE "CLAIM b00[1-3] vms=[0-9]+ active=\[b00[0-3] b00[1-3]\]" "$CUA22_RUNS/ro1/events.log"; eq "ro1: a batch was claimed while the previous one still ran (overlap)" 0 $?
  grep -q "RUN b00[0-3] vms=[0-9] runner=r2" "$CUA22_RUNS/ro1/events.log"; eq "ro1: extra runners were started for a batch (r2)" 0 $?
  grep -q "runner_py=.*feed_runner.py" "$T/ro1.args"; eq "ro1: the runners were started through RUNNER_PY=feed_runner.py" 0 $?
  eq "ro1: b001's runners got its extra_args, no other batch did" "$(grep -c 'cua22.batch=b001' "$T/ro1.args") 0" \
     "$(grep 'cua22.batch=b001' "$T/ro1.args" | grep -c -- '--flag_b001 x') $(grep -v 'cua22.batch=b001' "$T/ro1.args" | grep -c -- '--flag_b001')"
  eq "ro1: b002's results went to results/s1 (result_subdir)" 6 "$(find "$CUA22_RUNS/ro1/results/s1" -name result.txt | wc -l)"
  eq "ro1: the worker's own runner args reached every runner" "$(grep -c . "$T/ro1.args")" "$(grep -c -- '--wflag 1' "$T/ro1.args")"
  eq "ro1: no containers left" 0 "$(n_gcp_containers)"
  eq "ro1: no claim without a done mark" 0 "$(held_claims ro1)"
  eq "ro1: no live runner left on the box" 0 "$(live_box_runners ro1)"
  eq "ro1: feed dirs removed after their batch" 0 "$(ls "$BOXRUNS/ro1/feed" 2>/dev/null | wc -l)"
  eq "ro1: state says exited" exited "$(st ro1 phase)"
  grep -q "label check ok" "$T/ro1.log"; eq "ro1: label check ran" 0 $?
  S status.sh ro1 > "$T/o.txt" 2>&1; grep -qE "^gcp +exited" "$T/o.txt" && grep -q "24/24 done" "$T/o.txt"; eq "ro1: status.sh shows gcp and 24/24" 0 $?
  vm=$(grep -o ' vms=[0-9.]*' "$CUA22_RUNS/ro1/done/b001" | cut -d= -f2)
  awk -v v="$vm" 'BEGIN{exit !(v > 0 && v <= 3)}'; eq "ro1: done vms is the time-averaged VM count (0 < $vm <= 3)" 0 $?
  # the same 24 tasks the classic way, for the record (no overlap, VMs idle in the tails)
  S make_queue.sh ro1c "$T/m24.json" 6 --shuffle none > /dev/null 2>&1; Xc=$T/ro1c.exec; : > "$Xc"
  t0=$(date +%s); FAKE_EXEC_LOG=$Xc FAKE_SLOW_IDS=t02,t08,t14,t20 FAKE_SLOW_SECS=6 R worker_remote_v2.sh ro1c $P 3 --host gcp $W --no-rolling > "$T/ro1c.log" 2>&1; t1=$(date +%s)
  eq "ro1c: --no-rolling runs the 24 tasks once, one batch at a time" "24 0" "$(n_done_events "$Xc") $(dup_done "$Xc")"
  c1=$(claim_line ro1c b001); d0=$(done_line ro1c b000); [ "$c1" -gt "$d0" ]; eq "ro1c: classic: b001 claimed after b000 done" 0 $?
  echo "  (classic run took $((t1 - t0))s for the same 24 tasks)"
fi

# ---------------------------------------------------------------------------------------------------------------
if want ctl; then section "ctl: park finishes the active batches and holds nothing; exit; daemon; resume"
  make_meta "$T/m36.json" 36
  S make_queue.sh ro2 "$T/m36.json" 6 --shuffle none > /dev/null 2>&1
  X=$T/ro2.exec; : > "$X"
  FAKE_EXEC_LOG=$X FAKE_TASK_SECS=1 FAKE_SLOW_IDS=t02,t08,t14,t20,t26,t32 FAKE_SLOW_SECS=4 R worker_remote_v2.sh ro2 $P 3 --host gcp $W --daemon > "$T/ro2.log" 2>&1 & WP=$!
  wait_for 40 "ro2: two batches active at once" '[[ "$(st ro2 batches)" == *,* ]]'
  S ctl.sh ro2 gcp 0 > /dev/null 2>&1
  wait_for 60 "ro2: parked after finishing the active batches" '[ "$(st ro2 phase)" = parked ]'
  eq "ro2: parked: no claim held" 0 "$(held_claims ro2)"
  eq "ro2: parked: no container" 0 "$(n_gcp_containers)"
  nq=$(unclaimed ro2); [ "$nq" -ge 1 ]; eq "ro2: parked: batches left unclaimed ($nq)" 0 $?
  sleep 4; eq "ro2: still nothing claimed while parked" "$nq" "$(unclaimed ro2)"
  S ctl.sh ro2 gcp 3 > /dev/null 2>&1
  wait_for 90 "ro2: resumed and all 36 tasks done" '[ "$(n_results ro2)" = 36 ]'
  wait_for 20 "ro2: daemon idles with an empty queue" '[ "$(st ro2 phase)" = idle ] && [ -z "$(st ro2 batch)" ]'
  S ctl.sh ro2 gcp exit > /dev/null 2>&1
  wait_for 20 "ro2: ctl exit -> the daemon exits" '! kill -0 $WP'
  wait $WP; eq "ro2: exit code 0" 0 $?
  eq "ro2: each task once" "36 0" "$(n_done_events "$X") $(dup_done "$X")"
  m=$(max_conc "$X"); [ "$m" -le 3 ]; eq "ro2: never more than 3 VMs (max $m)" 0 $?
  # exit while two batches are active: both finish, nothing new is claimed, the worker exits
  S make_queue.sh ro3 "$T/m36.json" 6 --shuffle none > /dev/null 2>&1; X3=$T/ro3.exec; : > "$X3"
  FAKE_EXEC_LOG=$X3 FAKE_SLOW_IDS=t02,t08,t14 FAKE_SLOW_SECS=4 R worker_remote_v2.sh ro3 $P 3 --host gcp $W > "$T/ro3.log" 2>&1 & WP=$!
  wait_for 40 "ro3: two batches active" '[[ "$(st ro3 batches)" == *,* ]]'
  act=$(st ro3 batches); S ctl.sh ro3 gcp exit > /dev/null 2>&1
  wait_for 60 "ro3: worker exits after ctl exit" '! kill -0 $WP'
  wait $WP; eq "ro3: exit code 0" 0 $?
  nd=$(ls "$CUA22_RUNS/ro3/done" | wc -l); nc=$(ls "$CUA22_RUNS/ro3/claims" | wc -l)
  eq "ro3: every claimed batch is done ($nc claimed, $nd done; active were $act)" "$nc" "$nd"
  [ "$(unclaimed ro3)" -ge 1 ]; eq "ro3: the rest stays queued for the next worker" 0 $?
  # a lower ctl never stops running runners, and new runners only fill up to it
  make_meta "$T/m24.json" 24
  S make_queue.sh ro4 "$T/m24.json" 6 --shuffle none > /dev/null 2>&1; X4=$T/ro4.exec; : > "$X4"
  FAKE_EXEC_LOG=$X4 FAKE_TASK_SECS=1 R worker_remote_v2.sh ro4 $P 4 --host gcp $W > "$T/ro4.log" 2>&1 & WP=$!
  wait_for 30 "ro4: running with 4" '[ "$(st ro4 used)" = 4 ]'
  S ctl.sh ro4 gcp 2 > /dev/null 2>&1; tc=$(date +%s.%N)
  wait $WP; eq "ro4: completes" "24 0" "$(n_done_events "$X4") $(dup_done "$X4")"
  late=$(awk -v t="$tc" '$1 > t + 3 && $2=="boot"' "$X4" | wc -l)
  m=$(awk -v t="$tc" '$2=="boot"{n++} $2=="rm"{n--} $1 > t + 12 && n > m {m=n} END{print m+0}' "$X4")
  [ "$m" -le 2 ]; eq "ro4: after ctl 2 the box settles at <= 2 VMs (max $m once the old runners drained; $late boots after the change)" 0 $?
fi

# ---------------------------------------------------------------------------------------------------------------
if want drain; then section "drain.sh during an overlap: every runner stopped, every claim released; resume completes"
  make_meta "$T/m30.json" 30
  S make_queue.sh ro5 "$T/m30.json" 6 --shuffle none > /dev/null 2>&1; X=$T/ro5.exec; : > "$X"
  FAKE_EXEC_LOG=$X FAKE_TASK_SECS=1 FAKE_SLOW_IDS=t02,t08,t14,t20,t26 FAKE_SLOW_SECS=5 R worker_remote_v2.sh ro5 $P 3 --host gcp $W > "$T/ro5.log" 2>&1 & WP=$!
  wait_for 40 "ro5: two batches active" '[[ "$(st ro5 batches)" == *,* ]]'
  S drain.sh ro5 gcp --wait 60 > "$T/ro5d.log" 2>&1; eq "ro5: drain.sh rc" 0 $?
  eq "ro5: no claim held after the drain" 0 "$(held_claims ro5)"
  eq "ro5: no container" 0 "$(n_gcp_containers)"
  eq "ro5: no live runner on the box" 0 "$(live_box_runners ro5)"
  eq "ro5: worker parked" parked "$(st ro5 phase)"
  grep -q "DRAIN b0.. released" "$CUA22_RUNS/ro5/events.log"; eq "ro5: DRAIN events" 0 $?
  S ctl.sh ro5 gcp 3 > /dev/null 2>&1
  wait_for 90 "ro5: resumed, 30 results" '[ "$(n_results ro5)" = 30 ]'
  S ctl.sh ro5 gcp exit > /dev/null 2>&1; wait $WP
  eq "ro5: no task done twice (drained tasks re-ran, finished ones were kept)" 0 "$(dup_done "$X")"
  eq "ro5: all batches done" 5 "$(ls "$CUA22_RUNS/ro5/done" | wc -l)"
  # dead worker: drain.sh --force cleans every batch/runner from the state file
  S make_queue.sh ro6 "$T/m30.json" 6 --shuffle none > /dev/null 2>&1; X6=$T/ro6.exec; : > "$X6"
  FAKE_EXEC_LOG=$X6 FAKE_SLOW_IDS=t02,t08,t14 FAKE_SLOW_SECS=6 R worker_remote_v2.sh ro6 $P 3 --host gcp $W > "$T/ro6.log" 2>&1 & WP=$!
  wait_for 40 "ro6: two batches active" '[[ "$(st ro6 batches)" == *,* ]]'
  kill -KILL "$(st ro6 worker_pid)"; wait $WP 2>/dev/null
  [ "$(live_box_runners ro6)" -ge 1 ]; eq "ro6: worker killed, its runner(s) still run on the box" 0 $?
  S drain.sh ro6 gcp --force > "$T/ro6d.log" 2>&1
  grep -q "rolling worker state" "$T/ro6d.log"; eq "ro6: drain.sh used the rolling clean-up" 0 $?
  eq "ro6: no claim held" 0 "$(held_claims ro6)"
  eq "ro6: no live runner on the box" 0 "$(live_box_runners ro6)"
  eq "ro6: no container" 0 "$(n_gcp_containers)"
fi

# ---------------------------------------------------------------------------------------------------------------
if want boxlost; then section "box unreachable during an overlap: BOX-LOST releases every claim, BOX-RECOVER, completes"
  make_meta "$T/m24.json" 24
  S make_queue.sh ro7 "$T/m24.json" 6 --shuffle none > /dev/null 2>&1; X=$T/ro7.exec; : > "$X"
  export FAKE_BOX_DOWN_FILE=$T/box_down
  CUA22_BOX_DOWN_SECS=3 FAKE_EXEC_LOG=$X FAKE_SLOW_IDS=t02,t08,t14,t20 FAKE_SLOW_SECS=5 R worker_remote_v2.sh ro7 $P 3 --host gcp $W > "$T/ro7.log" 2>&1 & WP=$!
  wait_for 40 "ro7: two batches active" '[[ "$(st ro7 batches)" == *,* ]]'
  touch "$FAKE_BOX_DOWN_FILE"
  wait_for 30 "ro7: BOX-LOST released the claims" '[ "$(held_claims ro7)" = 0 ] && grep -q BOX-LOST "$CUA22_RUNS/ro7/events.log"'
  eq "ro7: phase box_down" box_down "$(st ro7 phase)"
  rm -f "$FAKE_BOX_DOWN_FILE"
  wait $WP; eq "ro7: worker finished the run" 0 $?
  grep -q BOX-RECOVER "$CUA22_RUNS/ro7/events.log"; eq "ro7: BOX-RECOVER ran" 0 $?
  eq "ro7: 24 results" 24 "$(n_results ro7)"
  eq "ro7: no task done twice" 0 "$(dup_done "$X")"
  eq "ro7: nothing left on the box" "0 0" "$(n_gcp_containers) $(live_box_runners ro7)"
  unset FAKE_BOX_DOWN_FILE
fi

# ---------------------------------------------------------------------------------------------------------------
if want crash; then section "crashing runner: claim given back, 3 in a row stop the worker (rc 5)"
  make_meta "$T/m12.json" 12
  S make_queue.sh ro8 "$T/m12.json" 6 --shuffle none > /dev/null 2>&1
  FAKE_CRASH=1 CUA22_MIN_CRASH_SECS=30 CUA22_CRASH_NAP_UNIT=1 R worker_remote_v2.sh ro8 $P 3 --host gcp $W > "$T/ro8.log" 2>&1
  eq "ro8: exit code 5 after 3 crashes" 5 $?
  eq "ro8: 3 CRASH events" 3 "$(grep -c ' CRASH ' "$CUA22_RUNS/ro8/events.log")"
  eq "ro8: no claim held, nothing marked done" "0 0" "$(held_claims ro8) $(ls "$CUA22_RUNS/ro8/done" 2>/dev/null | wc -l)"
fi

# ---------------------------------------------------------------------------------------------------------------
if want classic; then section "fallbacks: other presets and runners that ignore RUNNER_PY run classic (one batch at a time)"
  make_meta "$T/m12.json" 12
  S make_queue.sh ro9 "$T/m12.json" 6 --shuffle none > /dev/null 2>&1; X=$T/ro9.exec; : > "$X"; : > "$T/ro9.args"
  FAKE_EXEC_LOG=$X FAKE_LOG_ARGS=$T/ro9.args R worker_remote_v2.sh ro9 holo4-27b-bash 3 --host gcp $W > "$T/ro9.log" 2>&1; eq "ro9: rc" 0 $?
  grep -q "mode=classic" "$T/ro9.log"; eq "ro9: a -bash preset runs classic" 0 $?
  grep -q "runner_py=$" "$T/ro9.args" && ! grep -q "feed_runner" "$T/ro9.args"; eq "ro9: no RUNNER_PY for classic runners" 0 $?
  eq "ro9: 12 tasks once" "12 0" "$(n_done_events "$X") $(dup_done "$X")"
  c1=$(claim_line ro9 b001); d0=$(done_line ro9 b000); [ "$c1" -gt "$d0" ]; eq "ro9: b001 claimed after b000 done" 0 $?
  S make_queue.sh ro10 "$T/m12.json" 6 --shuffle none > /dev/null 2>&1; X=$T/ro10.exec; : > "$X"
  CUA22_FEED_VERIFY_SECS=2 FAKE_IGNORE_RUNNER_PY=1 FAKE_EXEC_LOG=$X FAKE_SLOW_IDS=t02 FAKE_SLOW_SECS=5 R worker_remote_v2.sh ro10 $P 3 --host gcp $W > "$T/ro10.log" 2>&1; eq "ro10: rc" 0 $?
  grep -q "ROLLING-OFF" "$CUA22_RUNS/ro10/events.log"; eq "ro10: a runner that is not the feed runner switches rolling off" 0 $?
  eq "ro10: 12 tasks once, nothing emptied" "12 0 0" "$(n_done_events "$X") $(dup_done "$X") $(n_wiped "$X")"
fi

# ---------------------------------------------------------------------------------------------------------------
if want lock; then section "one worker per machine: v2 and the classic worker exclude each other"
  make_meta "$T/m12.json" 12
  S make_queue.sh ro11 "$T/m12.json" 6 --shuffle none > /dev/null 2>&1
  FAKE_TASK_SECS=3 R worker_remote_v2.sh ro11 $P 2 --host gcp $W > "$T/ro11.log" 2>&1 & WP=$!
  wait_for 20 "ro11: v2 running" '[ "$(st ro11 phase)" = running ]'
  R worker_remote.sh ro11 $P 2 --host gcp $W > "$T/ro11b.log" 2>&1; eq "ro11: classic worker refused (rc 4)" 4 $?
  wait $WP
  S make_queue.sh ro12 "$T/m12.json" 6 --shuffle none > /dev/null 2>&1; S make_queue.sh ro13 "$T/m12.json" 6 --shuffle none > /dev/null 2>&1
  FAKE_TASK_SECS=3 R worker_remote.sh ro12 $P 2 --host gcp $W > "$T/ro12.log" 2>&1 & WP=$!
  wait_for 20 "ro12: classic worker running" '[ "$(st ro12 phase)" = running ]'
  R worker_remote_v2.sh ro13 $P 2 --host gcp $W > "$T/ro13.log" 2>&1; eq "ro13: v2 refused while a classic worker holds the machine (rc 4)" 4 $?
  wait $WP
fi

cleanup_bg
summary
