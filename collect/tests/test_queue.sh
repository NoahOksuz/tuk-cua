#!/usr/bin/env bash
# End-to-end tests of the queue system with a fake runner / fake docker / fake ssh (see harness.sh).
#   bash tests/test_queue.sh [pattern]      # run only sections whose name contains <pattern>
# No real docker, VM, GPU, server or tmux session is touched.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/harness.sh"
ONLY=${1:-}
want() { [ -z "$ONLY" ] || [[ $1 == *$ONLY* ]]; }
trap 'cleanup_bg; for f in "$T"/runs/*/worker_*.state "$T"/laptop_runs/*/worker_*.state; do p=$(state_of "$f" worker_pid); [ -n "$p" ] && kill -KILL "$p" 2>/dev/null; p=$(state_of "$f" runner_pid); [ -n "$p" ] && kill -KILL "$p" 2>/dev/null; done 2>/dev/null; [ -z "${KEEP:-}" ] && rm -rf "$T"' EXIT
echo "test tree: $T"
make_meta "$T/meta14.json" 14
make_meta "$T/meta30.json" 30
SRV_W="--no-vllm-check --no-foreign-guard"

# -------------------------------------------------------------------------------------------------------------
if want queue; then section "make_queue: batching, determinism, taper, samples, refusal"
  S make_queue.sh q1 "$T/meta14.json" 4 --shuffle 7 > "$T/o.txt" 2>&1
  eq "q1: 4 batches for 14 tasks / size 4" 4 "$(ls "$CUA22_RUNS/q1/queue" | grep -vc opts)"
  eq "q1: all 14 tasks queued exactly once" 14 "$(cat "$CUA22_RUNS"/q1/queue/b*.json | grep -o '"t[0-9]*"' | sort -u | wc -l)"
  S make_queue.sh q1 "$T/meta14.json" 4 --shuffle 7 > "$T/o.txt" 2>&1; eq "q1: refuses to overwrite a queue without --force" 2 $?
  cp -r "$CUA22_RUNS/q1/queue" "$T/q1.queue.bak"
  S make_queue.sh q1 "$T/meta14.json" 4 --shuffle 7 --force > "$T/o.txt" 2>&1
  check "q1: --force with the same seed reproduces identical batches" diff -r "$T/q1.queue.bak" "$CUA22_RUNS/q1/queue"
  S make_queue.sh q2 "$T/meta14.json" 4 --taper > "$T/o.txt" 2>&1
  eq "q2 (taper): batch sizes 4,2,2,2,2,2" "4 2 2 2 2 2" "$(for f in "$CUA22_RUNS"/q2/queue/b*.json; do python3 -c "import json,sys;print(sum(len(v) for v in json.load(open(sys.argv[1])).values()))" "$f"; done | tr '\n' ' ' | sed 's/ $//')"
  S make_queue.sh q3 "$T/meta14.json" 5 --shuffle none --samples 2 > "$T/o.txt" 2>&1
  eq "q3 (2 samples): 6 batches" 6 "$(ls "$CUA22_RUNS/q3/queue" | grep -vc opts)"
  eq "q3: second half carries result_subdir s1" "s1" "$(python3 -c "import json;print(json.load(open('$CUA22_RUNS/q3/queue/b003.opts.json'))['result_subdir'])")"
  echo '{"chrome":["a","a"]}' > "$T/dup.json"; S make_queue.sh q4 "$T/dup.json" 2 > "$T/o.txt" 2>&1; eq "duplicate task ids are rejected" 1 $?
fi

# -------------------------------------------------------------------------------------------------------------
if want server; then section "server worker: full run, VM counts from the memwatch rule recorded per batch"
  S make_queue.sh s1 "$T/meta30.json" 5 > /dev/null 2>&1
  good_memwatch
  S worker_server.sh s1 fakeP 3 $SRV_W > "$T/s1.log" 2>&1; eq "s1: worker exit code" 0 $?
  eq "s1: 30 results" 30 "$(n_results s1)"
  eq "s1: 6 done files" 6 "$(ls "$CUA22_RUNS/s1/done" | wc -l)"
  eq "s1: healthy memwatch -> 3 then 4 VMs, per batch in done/" "b000:4 b001:4 b002:4 b003:4 b004:4 b005:4 " "$(done_vms s1)"
  eq "s1: no containers left" 0 "$(n_containers)"
  eq "s1: preset bound in ctl/preset" fakeP "$(cat "$CUA22_RUNS/s1/ctl/preset")"
  # scale down by memwatch: pressure -> 3
  S make_queue.sh s2 "$T/meta14.json" 7 > /dev/null 2>&1
  bad_memwatch
  S worker_server.sh s2 fakeP 4 $SRV_W > "$T/s2.log" 2>&1
  eq "s2: memory pressure -> 4 start drops to 3 at the first boundary" "b000:3 b001:3 " "$(done_vms s2)"
  grep -q "auto: server VMs 4 -> 3" "$T/s2.log"; eq "s2: scale-down logged" 0 $?
  # preset mismatch
  S worker_server.sh s1 otherP $SRV_W > "$T/o.txt" 2>&1; eq "preset mismatch is refused (rc 2)" 2 $?
  # second worker on the same machine
  S make_queue.sh s3 "$T/meta14.json" 7 > /dev/null 2>&1; good_memwatch
  FAKE_TASK_SECS=4 S worker_server.sh s3 fakeP 3 $SRV_W > "$T/s3.log" 2>&1 & W=$!
  wait_for 15 "s3: worker running" grep -q phase=running "$CUA22_RUNS/s3/worker_server.state"
  S worker_server.sh s3 fakeP 3 $SRV_W > "$T/o.txt" 2>&1; eq "second worker on one machine is refused (rc 4)" 4 $?
  S worker_server.sh s2 fakeP 3 $SRV_W > "$T/o.txt" 2>&1; eq "... even for another run (machine lock, rc 4)" 4 $?
  wait $W; eq "s3: first worker still finished everything" 14 "$(n_results s3)"
fi

# -------------------------------------------------------------------------------------------------------------
if want both; then section "server + laptop share one queue: atomic claims, results synced back"
  S make_queue.sh b1 "$T/meta30.json" 3 > /dev/null 2>&1; good_memwatch
  : > "$T/args.log"
  FAKE_LOG_ARGS=$T/args.log FAKE_TASK_SECS=2 S worker_server.sh b1 fakeP 3 $SRV_W > "$T/b1s.log" 2>&1 & W1=$!
  FAKE_LOG_ARGS=$T/args.log FAKE_TASK_SECS=2 L worker_laptop.sh b1 fakeP 2 $SRV_W > "$T/b1l.log" 2>&1 & W2=$!
  wait $W1 $W2
  eq "b1: all 30 results on the queue host" 30 "$(n_results b1)"
  eq "b1: 10 batches done" 10 "$(ls "$CUA22_RUNS/b1/done" | wc -l)"
  eq "b1: every batch ran exactly once" 10 "$(awk '{print $2}' "$T/args.log" | sort -u | wc -l)"
  nl=$(grep -l 'machine=laptop' "$CUA22_RUNS"/b1/done/* | wc -l); ns=$(grep -l 'machine=server' "$CUA22_RUNS"/b1/done/* | wc -l)
  [ "$nl" -ge 1 ] && [ "$ns" -ge 1 ]; eq "b1: both machines took batches (laptop=$nl server=$ns)" 0 $?
  eq "b1: laptop batches recorded vms=2" "" "$(grep -h 'machine=laptop' "$CUA22_RUNS"/b1/done/* | grep -vc 'vms=2' | grep -v '^0$')"
  eq "b1: laptop results exist in the laptop's local tree too" "$((nl * 3))" "$(find "$CUA22_LOCAL_RUNS/b1/results" -name result.txt | wc -l)"
  eq "b1: no containers left" 0 "$(n_containers)"
  eq "b1: ctl/laptop_vms bound to the CLI value" 2 "$(cat "$CUA22_RUNS/b1/ctl/laptop_vms")"
  S status.sh b1 > "$T/status.txt" 2>&1
  grep -q "30/30 done" "$T/status.txt"; eq "status: shows 30/30" 0 $?
  grep -qE "^laptop " "$T/status.txt" && grep -qE "^server " "$T/status.txt"; eq "status: one line per machine" 0 $?
fi

# -------------------------------------------------------------------------------------------------------------
if want scale; then section "graceful scale-down through the ctl file (next batch boundary)"
  S make_queue.sh c1 "$T/meta30.json" 4 --shuffle none > /dev/null 2>&1
  FAKE_TASK_SECS=2 L worker_laptop.sh c1 fakeP 4 $SRV_W --poll 2 > "$T/c1.log" 2>&1 & W=$!
  wait_for 20 "c1: first batch running with 4 VMs" grep -q 'vms=4' "$CUA22_RUNS/c1/claims/b000/owner"
  S ctl.sh c1 laptop 2 > /dev/null 2>&1
  eq "c1: ctl/laptop_vms now 2" 2 "$(cat "$CUA22_RUNS/c1/ctl/laptop_vms")"
  wait_for 40 "c1: second batch claimed" test -f "$CUA22_RUNS/c1/claims/b001/owner"
  eq "c1: batch b000 stays at 4 VMs (running batch is not touched)" 4 "$(grep -o 'vms=[0-9]*' "$CUA22_RUNS/c1/done/b000" | cut -d= -f2)"
  eq "c1: b001 starts with 2 VMs" 2 "$(grep -o 'vms=[0-9]*' "$CUA22_RUNS/c1/claims/b001/owner" | cut -d= -f2)"
  S ctl.sh c1 laptop 0 > /dev/null 2>&1
  wait_for 40 "c1: worker parks after b001 (no claim for b002)" grep -q phase=parked "$CUA22_LOCAL_RUNS/c1/worker_laptop.state"
  eq "c1: no b002 claim while parked" no "$([ -d "$CUA22_RUNS/c1/claims/b002" ] && echo yes || echo no)"
  eq "c1: parked worker holds no container" 0 "$(n_containers)"
  S ctl.sh c1 laptop 3 > /dev/null 2>&1
  wait_for 30 "c1: resumes with 3 VMs" grep -q 'vms=3' "$CUA22_RUNS/c1/claims/b002/owner"
  S ctl.sh c1 laptop exit > /dev/null 2>&1
  wait $W; eq "c1: worker exited on ctl exit" 0 $?
  eq "c1: done vms sequence 4,2,3" "b000:4 b001:2 b002:3 " "$(done_vms c1)"
  # save/restore around a GPU job's park (2026-12-04): restore only undoes our own park
  S ctl.sh c1 laptop 3 > /dev/null 2>&1; S ctl.sh c1 laptop save gpujob > /dev/null 2>&1; S ctl.sh c1 laptop 0 > /dev/null 2>&1
  S ctl.sh c1 laptop restore gpujob > /dev/null 2>&1
  eq "c1: restore puts the saved value back" 3 "$(cat "$CUA22_RUNS/c1/ctl/laptop_vms")"
  eq "c1: restore forgets the saved value" no "$([ -e "$CUA22_RUNS/c1/ctl_saved/laptop_vms.gpujob" ] && echo yes || echo no)"
  S ctl.sh c1 laptop 0 > /dev/null 2>&1; S ctl.sh c1 laptop save gpujob > /dev/null 2>&1; S ctl.sh c1 laptop restore gpujob > /dev/null 2>&1
  eq "c1: a machine parked before the job stays parked" 0 "$(cat "$CUA22_RUNS/c1/ctl/laptop_vms")"
  S ctl.sh c1 laptop 2 > /dev/null 2>&1; S ctl.sh c1 laptop save gpujob > /dev/null 2>&1; S ctl.sh c1 laptop 0 > /dev/null 2>&1
  S ctl.sh c1 laptop 5 > /dev/null 2>&1; S ctl.sh c1 laptop restore gpujob > /dev/null 2>&1
  eq "c1: a value set by someone else during the park is kept" 5 "$(cat "$CUA22_RUNS/c1/ctl/laptop_vms")"
  S ctl.sh c1 laptop restore nosuchtag > /dev/null 2>&1
  eq "c1: restore without a save changes nothing" 5 "$(cat "$CUA22_RUNS/c1/ctl/laptop_vms")"
  S ctl.sh c1 server save gpujob > /dev/null 2>&1; S ctl.sh c1 server 0 > /dev/null 2>&1; S ctl.sh c1 server restore gpujob > /dev/null 2>&1
  eq "c1: an unset value is restored to unset" no "$([ -e "$CUA22_RUNS/c1/ctl/server_vms" ] && echo yes || echo no)"
fi

# -------------------------------------------------------------------------------------------------------------
if want drain; then section "drain: release the running batch cleanly, by PID, only our containers"
  S make_queue.sh d1 "$T/meta14.json" 6 --shuffle none > /dev/null 2>&1
  # bystanders: a foreign unlabelled OSWorld container, a server-labelled container of the same run, a decoy process
  "$DOCKER" run -d happysixd/osworld-docker > "$T/foreign.id"
  "$DOCKER" run -d --label cua22.managed=1 --label cua22.run=d1 --label cua22.machine=server happysixd/osworld-docker > "$T/srvc.id"
  bash -c 'exec -a "fake_runner.sh decoy d1 batch" sleep 600' & DECOY=$!
  : > "$T/d1.args"
  FAKE_LOG_ARGS=$T/d1.args FAKE_TASK_SECS=8 L worker_laptop.sh d1 fakeP 3 $SRV_W --poll 2 > "$T/d1.log" 2>&1 & W=$!
  wait_for 20 "d1: runner started" grep -q 'phase=running' "$CUA22_LOCAL_RUNS/d1/worker_laptop.state"
  RP=$(state_of "$CUA22_LOCAL_RUNS/d1/worker_laptop.state" runner_pid); WP=$(state_of "$CUA22_LOCAL_RUNS/d1/worker_laptop.state" worker_pid)
  wait_for 10 "d1: 3 labelled laptop containers exist" 'test "$(n_containers --filter label=cua22.machine=laptop)" = 3'
  # let one task finish (6 s per task, 3 lanes -> first wave ends ~6 s)
  wait_for 40 "d1: first wave finished and synced (3 results) while the batch still runs" 'test "$(n_results d1)" -ge 3'
  L drain.sh d1 laptop --wait 60 > "$T/d1.drain.log" 2>&1; eq "d1: drain.sh exit code" 0 $?
  eq "d1: runner pid $RP is gone" no "$(kill -0 "$RP" 2>/dev/null && echo yes || echo no)"
  eq "d1: no laptop-labelled container left" 0 "$(n_containers --filter label=cua22.machine=laptop)"
  eq "d1: foreign container untouched" 1 "$("$DOCKER" ps -aq | grep -cF "$(cat "$T/foreign.id")")"
  eq "d1: server-labelled container of the same run untouched" 1 "$("$DOCKER" ps -aq | grep -cF "$(cat "$T/srvc.id")")"
  eq "d1: decoy process whose cmdline mentions fake_runner.sh survived" yes "$(kill -0 $DECOY 2>/dev/null && echo yes || echo no)"
  eq "d1: worker itself still alive (parked)" yes "$(kill -0 "$WP" 2>/dev/null && echo yes || echo no)"
  eq "d1: worker phase parked" parked "$(state_of "$CUA22_LOCAL_RUNS/d1/worker_laptop.state" phase)"
  eq "d1: claim released" no "$([ -d "$CUA22_RUNS/d1/claims/b000" ] && echo yes || echo no)"
  eq "d1: no done mark for the drained batch" no "$([ -e "$CUA22_RUNS/d1/done/b000" ] && echo yes || echo no)"
  n_fin=$(n_results d1); [ "$n_fin" -ge 3 ]; eq "d1: finished tasks intact on the queue host ($n_fin)" 0 $?
  grep -q 'DRAIN b000' "$CUA22_RUNS/d1/events.log"; eq "d1: DRAIN in events.log" 0 $?
  eq "d1: ctl/laptop_vms = 0" 0 "$(cat "$CUA22_RUNS/d1/ctl/laptop_vms")"
  # resume: same batch is claimed again and only unfinished tasks run
  S ctl.sh d1 laptop 3 > /dev/null 2>&1
  wait_for 40 "d1: batch b000 re-claimed after resume" test -f "$CUA22_RUNS/d1/claims/b000/owner"
  wait_for 120 "d1: all 14 tasks finished" 'test "$(n_results d1)" = 14'
  S ctl.sh d1 laptop exit > /dev/null 2>&1
  wait $W
  eq "d1: all 14 tasks finished in the end" 14 "$(n_results d1)"
  second=$(grep -c 'queue/b000.todo.json\|work_laptop/b000.todo.json' "$T/d1.args"); eq "d1: b000 started twice (drain + resume)" 2 "$second"
  eq "d1: nothing left" 0 "$(n_containers --filter label=cua22.machine=laptop)"
  kill $DECOY 2>/dev/null
  "$DOCKER" rm -f "$(cat "$T/foreign.id")" "$(cat "$T/srvc.id")" >/dev/null
fi

# -------------------------------------------------------------------------------------------------------------
if want orphan; then section "drain when the worker is dead (kill -9): cleanup from the state file"
  S make_queue.sh o1 "$T/meta14.json" 6 --shuffle none > /dev/null 2>&1
  FAKE_TASK_SECS=6 L worker_laptop.sh o1 fakeP 3 $SRV_W > "$T/o1.log" 2>&1 & W=$!
  wait_for 20 "o1: runner started" grep -q 'phase=running' "$CUA22_LOCAL_RUNS/o1/worker_laptop.state"
  RP=$(state_of "$CUA22_LOCAL_RUNS/o1/worker_laptop.state" runner_pid); WP=$(state_of "$CUA22_LOCAL_RUNS/o1/worker_laptop.state" worker_pid)
  kill -KILL "$WP"; sleep 1
  eq "o1: runner orphaned but alive" yes "$(kill -0 "$RP" 2>/dev/null && echo yes || echo no)"
  eq "o1: 3 containers still up" 3 "$(n_containers --filter label=cua22.machine=laptop)"
  L drain.sh o1 laptop > "$T/o1.drain.log" 2>&1; eq "o1: drain.sh exit code" 0 $?
  eq "o1: orphaned runner killed" no "$(kill -0 "$RP" 2>/dev/null && echo yes || echo no)"
  eq "o1: containers removed" 0 "$(n_containers --filter label=cua22.machine=laptop)"
  eq "o1: claim released" no "$([ -d "$CUA22_RUNS/o1/claims/b000" ] && echo yes || echo no)"
  wait $W 2>/dev/null
  # PID reuse safety: a state file naming a live but different process (wrong start time) must not be killed
  bash -c 'exec sleep 600' & INNOCENT=$!
  sed -i "s/^runner_pid=.*/runner_pid=$INNOCENT/; s/^runner_start=.*/runner_start=1/; s/^batch=.*/batch=/" "$CUA22_LOCAL_RUNS/o1/worker_laptop.state"
  L drain.sh o1 laptop > "$T/o1.drain2.log" 2>&1
  eq "o1: process with a mismatching start time is NOT killed (pid reuse guard)" yes "$(kill -0 $INNOCENT 2>/dev/null && echo yes || echo no)"
  kill $INNOCENT 2>/dev/null
fi

# -------------------------------------------------------------------------------------------------------------
if want signal; then section "SIGTERM to the worker == drain + exit (Ctrl-C / tmux kill-session)"
  S make_queue.sh g1 "$T/meta14.json" 6 --shuffle none > /dev/null 2>&1; good_memwatch
  FAKE_LEAK_ON_TERM=1 FAKE_TASK_SECS=6 S worker_server.sh g1 fakeP 3 $SRV_W > "$T/g1.log" 2>&1 & W=$!
  wait_for 20 "g1: runner started" grep -q 'phase=running' "$CUA22_RUNS/g1/worker_server.state"
  WP=$(state_of "$CUA22_RUNS/g1/worker_server.state" worker_pid); RP=$(state_of "$CUA22_RUNS/g1/worker_server.state" runner_pid)
  kill -TERM "$WP"; wait $W
  eq "g1: runner gone" no "$(kill -0 "$RP" 2>/dev/null && echo yes || echo no)"
  eq "g1: containers the runner leaked on SIGTERM were removed by label" 0 "$(n_containers)"
  eq "g1: claim released" no "$([ -d "$CUA22_RUNS/g1/claims/b000" ] && echo yes || echo no)"
  S status.sh g1 > "$T/o.txt" 2>&1; grep -q "0 running" "$T/o.txt"; eq "g1: status shows nothing running" 0 $?
  # a runner that ignores SIGTERM needs SIGKILL
  FAKE_IGNORE_TERM=1 FAKE_TASK_SECS=30 CUA22_KILL_GRACE=3 S worker_server.sh g1 fakeP 3 $SRV_W > "$T/g1b.log" 2>&1 & W=$!
  wait_for 20 "g1: runner restarted" grep -q 'phase=running' "$CUA22_RUNS/g1/worker_server.state"
  WP=$(state_of "$CUA22_RUNS/g1/worker_server.state" worker_pid); RP=$(state_of "$CUA22_RUNS/g1/worker_server.state" runner_pid)
  S drain.sh g1 server --exit --wait 60 > "$T/g1c.log" 2>&1
  eq "g1: SIGTERM-ignoring runner killed by SIGKILL (and its lanes)" no "$(kill -0 "$RP" 2>/dev/null && echo yes || echo no)"
  eq "g1: lanes of the runner gone too" 0 "$(ps -eo pid=,ppid= | awk -v r="$RP" '$2==r' | wc -l)"
  wait $W; eq "g1: --exit made the worker exit" no "$(kill -0 "$WP" 2>/dev/null && echo yes || echo no)"
  eq "g1: containers gone" 0 "$(n_containers)"
fi

# -------------------------------------------------------------------------------------------------------------
if want crash; then section "crash loop: a runner that dies at once must not burn through the queue"
  S make_queue.sh k1 "$T/meta14.json" 3 > /dev/null 2>&1; good_memwatch
  FAKE_CRASH=1 S worker_server.sh k1 fakeP 3 $SRV_W > "$T/k1.log" 2>&1; eq "k1: worker gives up with rc 5 after 3 crashes" 5 $?
  eq "k1: no batch was marked done" 0 "$(ls "$CUA22_RUNS/k1/done" | wc -l)"
  eq "k1: no claim left behind" 0 "$(ls "$CUA22_RUNS/k1/claims" | wc -l)"
  S make_queue.sh k2 "$T/meta14.json" 3 > /dev/null 2>&1
  FAKE_CRASH=rc0 S worker_server.sh k2 fakeP 3 $SRV_W > "$T/k2.log" 2>&1; eq "k2: rc-0 runner that finished nothing counts as a crash (rc 5)" 5 $?
  eq "k2: no batch was marked done" 0 "$(ls "$CUA22_RUNS/k2/done" | wc -l)"
  eq "k2: no claim left behind" 0 "$(ls "$CUA22_RUNS/k2/claims" | wc -l)"
fi

# -------------------------------------------------------------------------------------------------------------
if want final; then section "finalize: tasks without result.txt are re-run"
  S make_queue.sh f1 "$T/meta14.json" 5 > /dev/null 2>&1; good_memwatch
  FAKE_FAIL_TASKS=t03,t07 S worker_server.sh f1 fakeP 3 $SRV_W > "$T/f1.log" 2>&1
  eq "f1: 12 of 14 finished" 12 "$(n_results f1)"
  grep -q 'missing=1\|missing=2' "$CUA22_RUNS"/f1/done/* ; eq "f1: done files record missing tasks" 0 $?
  S finalize.sh f1 --dry-run > "$T/f1.fin0.log" 2>&1; grep -q "would queue 2" "$T/f1.fin0.log"; eq "f1: dry-run reports 2 tasks" 0 $?
  S finalize.sh f1 --batch-size 4 > "$T/f1.fin1.log" 2>&1; eq "f1: finalize rc" 0 $?
  ls "$CUA22_RUNS/f1/queue" | grep -q '^r1_000.json'; eq "f1: retry batch r1_000 created" 0 $?
  eq "f1: retry batch holds exactly the 2 failed tasks" "t03 t07" "$(python3 -c "import json;print(' '.join(sorted(i for v in json.load(open('$CUA22_RUNS/f1/queue/r1_000.json')).values() for i in v)))")"
  S finalize.sh f1 > "$T/f1.fin1b.log" 2>&1; grep -q "0 to re-queue" "$T/f1.fin1b.log"; eq "f1: second finalize does not duplicate queued tasks" 0 $?
  S worker_server.sh f1 fakeP 3 $SRV_W > "$T/f1b.log" 2>&1
  eq "f1: after the retry run all 14 are finished" 14 "$(n_results f1)"
  S finalize.sh f1 > "$T/f1.fin2.log" 2>&1; eq "f1: nothing left -> rc 0" 0 $?
  # permanent failure: capped
  S make_queue.sh f2 "$T/meta14.json" 7 > /dev/null 2>&1
  # fake tasks take 1 s: without MIN_CRASH_SECS=0 a retry batch that finishes nothing would count as a crash (k2), not as a retry
  for r in 1 2 3; do CUA22_MIN_CRASH_SECS=0 FAKE_FAIL_TASKS=t05 S worker_server.sh f2 fakeP 3 $SRV_W > "$T/f2.$r.log" 2>&1; S finalize.sh f2 --max-retries 2 --batch-size 3 > "$T/f2.fin$r.log" 2>&1; echo "round $r rc=$?" >> "$T/f2.rounds"; done
  eq "f2: third finalize gives up on t05 (rc 3)" "round 1 rc=0 round 2 rc=0 round 3 rc=3" "$(tr '\n' ' ' < "$T/f2.rounds" | sed 's/ $//')"
  grep -q "GIVING UP (retried 2x): .*/t05" "$T/f2.fin3.log"; eq "f2: reported as GIVING UP" 0 $?
  # stale claim of a dead worker
  S make_queue.sh f3 "$T/meta14.json" 7 > /dev/null 2>&1
  mkdir "$CUA22_RUNS/f3/claims/b000"; echo "laptop 2026-01-01_00:00:00 vms=5 pid=1" > "$CUA22_RUNS/f3/claims/b000/owner"; touch "$CUA22_RUNS/f3/claims/b000/heartbeat"
  touch -d '2 hours ago' "$CUA22_RUNS/f3/claims/b000" "$CUA22_RUNS/f3/claims/b000/owner" "$CUA22_RUNS/f3/claims/b000/heartbeat"
  S status.sh f3 > "$T/o.txt" 2>&1; grep -q "1 stale" "$T/o.txt"; eq "f3: status flags the stale claim (no heartbeat for 2 h)" 0 $?
  grep -q "no heartbeat for 2h" "$T/o.txt"; eq "f3: ... with the age in the note" 0 $?
  S finalize.sh f3 --release-stale 600 > "$T/f3.log" 2>&1
  eq "f3: stale claim released" no "$([ -d "$CUA22_RUNS/f3/claims/b000" ] && echo yes || echo no)"
fi

# -------------------------------------------------------------------------------------------------------------
if want guard; then section "readiness gates: foreign containers, legacy workers, served model"
  S make_queue.sh h1 "$T/meta14.json" 7 > /dev/null 2>&1; good_memwatch
  for i in 1 2; do "$DOCKER" run -d happysixd/osworld-docker >> "$T/foreign.ids"; done
  : > "$T/h1.args"
  FAKE_LOG_ARGS=$T/h1.args S worker_server.sh h1 fakeP 4 --no-vllm-check > "$T/h1.log" 2>&1
  grep -q "limiting to 2 VM" "$T/h1.log"; eq "h1: 2 foreign containers on a cap-4 machine -> 2 VMs" 0 $?
  eq "h1: runner started with 2" 2 "$(awk '{print $4}' "$T/h1.args" | sort -u | tr '\n' ' ' | sed 's/ $//')"
  S make_queue.sh h2 "$T/meta14.json" 7 > /dev/null 2>&1
  for i in 3 4; do "$DOCKER" run -d happysixd/osworld-docker >> "$T/foreign.ids"; done
  ( sleep 6; for id in $(cat "$T/foreign.ids"); do "$DOCKER" rm -f "$id" >/dev/null; done ) &
  CUA22_POLL=2 S worker_server.sh h2 fakeP 3 --no-vllm-check --poll 2 > "$T/h2.log" 2>&1
  grep -q "machine busy" "$T/h2.log"; eq "h2: waits while 4 foreign containers occupy the machine" 0 $?
  eq "h2: and finishes once they are gone" 14 "$(n_results h2)"
  # legacy worker process detection
  bash -c 'exec -a "bash /x/runs/worker_decoy_cua22test.sh 3" sleep 600' & LEG=$!
  S make_queue.sh h3 "$T/meta14.json" 7 > /dev/null 2>&1
  ( sleep 5; kill $LEG ) &
  CUA22_LEGACY_RE='worker_decoy_cua22test[.]sh$' S worker_server.sh h3 fakeP 3 --no-vllm-check --poll 2 > "$T/h3.log" 2>&1
  grep -q "legacy worker" "$T/h3.log"; eq "h3: waits for a legacy worker process" 0 $?
  # vllm check against a stub endpoint that serves the wrong model
  mkdir -p "$T/www/v1"; echo '{"object":"list","data":[{"id":"EvoCUA"}]}' > "$T/www/v1/models"
  python3 -m http.server 18999 --bind 127.0.0.1 --directory "$T/www" > /dev/null 2>&1 & HTTP=$!
  sleep 1
  S make_queue.sh h4 "$T/meta14.json" 7 > /dev/null 2>&1
  CUA22_VLLM_URL=http://127.0.0.1:18999/v1 CUA22_VLLM_MAX_WAIT=4 S worker_server.sh h4 fakeP 3 --no-foreign-guard --poll 2 > "$T/h4.log" 2>&1
  eq "h4: model not served -> gives up with rc 3 before claiming" 3 $?
  grep -q "not 'fakeP'" "$T/h4.log"; eq "h4: message names what the endpoint serves" 0 $?
  eq "h4: nothing claimed" 0 "$(ls "$CUA22_RUNS/h4/claims" | wc -l)"
  echo '{"object":"list","data":[{"id":"fakeP"}]}' > "$T/www/v1/models"
  CUA22_VLLM_URL=http://127.0.0.1:18999/v1 S worker_server.sh h4 fakeP 3 --no-foreign-guard > "$T/h4b.log" 2>&1
  eq "h4: correct model served -> runs" 14 "$(n_results h4)"
  kill $HTTP 2>/dev/null
fi

# -------------------------------------------------------------------------------------------------------------
if want dry; then section "--dry-run changes nothing on the queue host"
  S make_queue.sh y1 "$T/meta14.json" 7 > /dev/null 2>&1; good_memwatch
  before=$(cd "$CUA22_RUNS/y1" && find . | sort | md5sum)
  S worker_server.sh y1 fakeP 3 --dry-run --no-vllm-check --no-foreign-guard > "$T/y1.log" 2>&1; eq "y1: dry-run rc" 0 $?
  grep -q "dry-run\] would run" "$T/y1.log"; eq "y1: prints the runner command" 0 $?
  eq "y1: queue host tree identical afterwards (no claim, no state, no ctl)" "$before" "$(cd "$CUA22_RUNS/y1" && find . | sort | md5sum)"
fi

# -------------------------------------------------------------------------------------------------------------
if want label; then section "label self-check: warn loudly when the shim did not label the runner's containers"
  S make_queue.sh lb1 "$T/meta14.json" 7 > /dev/null 2>&1; good_memwatch
  CUA22_LABEL_CHECK_SECS=2 FAKE_TASK_SECS=4 S worker_server.sh lb1 fakeP 3 $SRV_W --max-batches 1 > "$T/lb1.log" 2>&1
  grep -q "label check ok" "$T/lb1.log"; eq "lb1: labelled containers -> label check ok" 0 $?
  grep -q "LABEL CHECK FAILED" "$T/lb1.log"; eq "lb1: ... and no warning" 1 $?
  S make_queue.sh lb2 "$T/meta14.json" 7 > /dev/null 2>&1
  FAKE_NO_LABELS=1 CUA22_LABEL_CHECK_SECS=2 FAKE_TASK_SECS=4 S worker_server.sh lb2 fakeP 3 $SRV_W --max-batches 1 > "$T/lb2.log" 2>&1
  grep -q "LABEL CHECK FAILED" "$T/lb2.log"; eq "lb2: unlabelled containers -> loud warning" 0 $?
  grep -q "LABEL-MISSING" "$CUA22_RUNS/lb2/events.log"; eq "lb2: ... and an event for status/ops" 0 $?
  "$DOCKER" ps -aq | xargs -r "$DOCKER" rm -f > /dev/null
fi

# -------------------------------------------------------------------------------------------------------------
if want sampler; then section "memwatch sampler: started only when no fresh log exists, stopped with the worker"
  S make_queue.sh m1 "$T/meta14.json" 7 > /dev/null 2>&1
  before=$(cd "$CUA22_RUNS/m1" && find . | sort | md5sum)
  ( unset MEMWATCH_LOG; S worker_server.sh m1 fakeP 3 --dry-run --no-vllm-check --no-foreign-guard ) > "$T/m1.dry.log" 2>&1
  eq "m1: dry-run without a fresh memwatch log starts no sampler and writes nothing" "$before" "$(cd "$CUA22_RUNS/m1" && find . | sort | md5sum)"
  ( unset MEMWATCH_LOG; MEMWATCH_SECS=1 S worker_server.sh m1 fakeP 3 --no-vllm-check --no-foreign-guard ) > "$T/m1.log" 2>&1 & W=$!
  wait_for 20 "m1: worker started its own sampler" grep -q "started own sampler" "$T/m1.log"
  SP=$(sed -n 's/.*started own sampler pid \([0-9]*\).*/\1/p' "$T/m1.log" | head -1)
  wait $W
  eq "m1: sampler wrote the memwatch format" 1 "$(grep -cE '^[0-9:]+ avail_MB=[0-9]+ disk_free_GB=[0-9]+ si=[0-9]+ so=[0-9]+$' "$CUA22_RUNS/m1/logs/memwatch.log" | awk '{print ($1>=1)?1:0}')"
  eq "m1: sampler stopped with the worker" no "$(kill -0 "$SP" 2>/dev/null && echo yes || echo no)"
  eq "m1: 14 results" 14 "$(n_results m1)"
fi

# -------------------------------------------------------------------------------------------------------------
if want ssh; then section "laptop: periodic sync of finished tasks, ssh outage in the middle of a batch"
  S make_queue.sh z1 "$T/meta14.json" 7 --shuffle none > /dev/null 2>&1
  export FAKE_SSH_DOWN_FILE=$T/ssh_down
  FAKE_TASK_SECS=4 L worker_laptop.sh z1 fakeP 2 $SRV_W > "$T/z1.log" 2>&1 & W=$!
  wait_for 20 "z1: batch running" grep -q phase=running "$CUA22_LOCAL_RUNS/z1/worker_laptop.state"
  wait_for 30 "z1: a finished task reached the queue host while the batch is still running" 'test "$(n_results z1)" -ge 1'
  grep -q "phase=running" "$CUA22_LOCAL_RUNS/z1/worker_laptop.state"; eq "z1: ... and the batch really was still running" 0 $?
  touch "$T/ssh_down"; sleep 5; rm -f "$T/ssh_down"
  wait $W; eq "z1: worker finished despite an ssh outage" 14 "$(n_results z1)"
  eq "z1: both batches done" 2 "$(ls "$CUA22_RUNS/z1/done" | wc -l)"
  unset FAKE_SSH_DOWN_FILE
fi

summary
