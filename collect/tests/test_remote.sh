#!/usr/bin/env bash
# Tests of the remote role (a VM host driven from the server over ssh) and of the reverse-tunnel supervisor, with a FAKE box
# (fake_box_ssh.sh: a local bash with HOME=$FAKE_BOX_HOME), fake docker and fake runner. Nothing reaches a real box.
#   bash tests/test_remote.sh [section]
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/harness.sh"
ONLY=${1:-}
want() { [ -z "$ONLY" ] || [[ $1 == *$ONLY* ]]; }
trap 'cleanup_bg; for f in "$T"/runs/*/worker_*.state; do p=$(state_of "$f" worker_pid); [ -n "$p" ] && kill -KILL "$p" 2>/dev/null; done 2>/dev/null; for f in "$FAKE_BOX_HOME"/cua22/vmhost/runs/*/rstate/*/runner.pid; do [ -f "$f" ] && { read -r p s < "$f"; kill -KILL "$p" 2>/dev/null; }; done 2>/dev/null; [ -z "${KEEP:-}" ] && rm -rf "$T"' EXIT
echo "test tree: $T"
make_meta "$T/meta14.json" 14
SRV_W="--no-vllm-check"
BOXRUNS=$FAKE_BOX_HOME/cua22/vmhost/runs
box_pid() { # box_pid RUN BATCH -> runner pid recorded in the box's state dir
  awk '{print $1}' "$BOXRUNS/$1/rstate/gcp.$2/runner.pid" 2>/dev/null
}
n_gcp_containers() { "$DOCKER" ps -aq --filter label=cua22.machine=gcp | wc -l; }
sid_of() { ps -o sid= -p "$1" 2>/dev/null | tr -d ' '; }

# ---------------------------------------------------------------------------------------------------------------
if want cfg; then section "host config: built-in gcp default, hosts.conf, env override"
  out=$(env -u CUA22_BOX_ADDR -u CUA22_BOX_KEY CUA22_HOSTS=/nonexistent bash -c "source $ORCH/lib/common.sh; BOX_NAME=gcp; load_host; echo \$BOX_USER@\$BOX_ADDR cap=\$BOX_CAP def=\$BOX_DEFAULT_VMS rel=\$BOX_VMHOST_REL key=\$BOX_KEY")
  eq "gcp built-in: user@203.0.113.10, cap 14, default 12" "user@203.0.113.10 cap=14 def=12 rel=cua22/vmhost key=$HOME/.ssh/cua22_gcp" "$out"
  echo "gcp addr=9.9.9.9 cap=8 default_vms=6 key=~/.ssh/other vmhost=cua22/vmhost2" > "$T/h2.conf"
  out=$(env -u CUA22_BOX_ADDR -u CUA22_BOX_KEY CUA22_HOSTS=$T/h2.conf bash -c "source $ORCH/lib/common.sh; BOX_NAME=gcp; load_host; echo \$BOX_ADDR cap=\$BOX_CAP def=\$BOX_DEFAULT_VMS rel=\$BOX_VMHOST_REL key=\$BOX_KEY")
  eq "hosts.conf overrides (addr, cap, default, key with ~, vmhost)" "9.9.9.9 cap=8 def=6 rel=cua22/vmhost2 key=$HOME/.ssh/other" "$out"
  echo "gcp addr=9.9.9.10" > "$T/h2.conf"      # the Spot IP changed: the file is re-read on every connection attempt
  out=$(env -u CUA22_BOX_ADDR CUA22_HOSTS=$T/h2.conf bash -c "source $ORCH/lib/common.sh; BOX_NAME=gcp; load_host; echo \$BOX_ADDR")
  eq "a changed address is picked up without restarting anything" 9.9.9.10 "$out"
  out=$(CUA22_ROLE=server bash -c "source $ORCH/lib/common.sh; unset CUA22_BOX_SSH; CUA22_TEST=1; setup_paths remote x" 2>&1 | tail -1)
  case $out in *refusing*) ok "CUA22_TEST=1 refuses a real ssh/docker for the box" ;; *) bad "test-mode guard missing: $out" ;; esac
fi

# ---------------------------------------------------------------------------------------------------------------
if want basic; then section "remote worker: batches run on the box, results pulled, done/ says machine=gcp vms=N"
  S make_queue.sh r1 "$T/meta14.json" 7 --shuffle none > /dev/null 2>&1
  : > "$T/r1.args"
  CUA22_LABEL_CHECK_SECS=2 FAKE_TASK_SECS=3 FAKE_LOG_ARGS=$T/r1.args R worker_remote.sh r1 fakeP 3 --host gcp $SRV_W > "$T/r1.log" 2>&1; eq "r1: worker exit code" 0 $?
  eq "r1: 14 results on the server" 14 "$(n_results r1)"
  eq "r1: the runner ran on the box (box-local results)" 14 "$(find "$BOXRUNS/r1/results" -name result.txt | wc -l)"
  eq "r1: both batches done by gcp with vms=3" "b000:3 b001:3 " "$(done_vms r1)"
  eq "r1: done lines say machine=gcp" 2 "$(grep -l 'machine=gcp' "$CUA22_RUNS"/r1/done/* | wc -l)"
  eq "r1: claims were taken by gcp" 2 "$(grep -l '^gcp ' "$CUA22_RUNS"/r1/claims/*/owner | wc -l)"
  grep -q "label check ok" "$T/r1.log"; eq "r1: label check ran on the box and passed" 0 $?
  eq "r1: no gcp containers left" 0 "$(n_gcp_containers)"
  check "r1: orchestration lib synced to the box" test -f "$FAKE_BOX_HOME/cua22/vmhost/orchestrate/lib/remote_ctl.sh"
  eq "r1: runner got the todo + labels (box side args)" 2 "$(grep -c 'cua22.machine=gcp' "$T/r1.args")"
  eq "r1: box state dir has rc=0" 0 "$(cat "$BOXRUNS/r1/rstate/gcp.b000/rc")"
  check "r1: runner log pulled back" test -f "$CUA22_RUNS/r1/logs/gcp_b000.remote.log"
  grep -q "gcp .*DONE b001" "$CUA22_RUNS/r1/events.log"; eq "r1: events.log has the DONE with machine" 0 $?
  S status.sh r1 > "$T/o.txt" 2>&1; grep -qE "^gcp " "$T/o.txt"; eq "r1: status shows a gcp row" 0 $?
  S finalize.sh r1 --dry-run > "$T/o.txt" 2>&1; eq "r1: finalize sees nothing missing" 0 $?
fi

# ---------------------------------------------------------------------------------------------------------------
if want share; then section "server + gcp share one queue (atomic claims across machines)"
  S make_queue.sh r2 "$T/meta14.json" 2 --shuffle none > /dev/null 2>&1; good_memwatch
  : > "$T/r2.args"
  FAKE_LOG_ARGS=$T/r2.args FAKE_TASK_SECS=2 S worker_server.sh r2 fakeP 3 --no-vllm-check --no-foreign-guard > "$T/r2s.log" 2>&1 & W1=$!
  FAKE_LOG_ARGS=$T/r2.args FAKE_TASK_SECS=2 R worker_remote.sh r2 fakeP 2 --host gcp $SRV_W > "$T/r2g.log" 2>&1 & W2=$!
  wait $W1 $W2
  eq "r2: all 14 results" 14 "$(n_results r2)"
  ng=$(grep -l 'machine=gcp' "$CUA22_RUNS"/r2/done/* | wc -l); ns=$(grep -l 'machine=server' "$CUA22_RUNS"/r2/done/* | wc -l)
  [ "$ng" -ge 1 ] && [ "$ns" -ge 1 ]; eq "r2: both machines took batches (gcp=$ng server=$ns)" 0 $?
  eq "r2: every batch ran exactly once (7 distinct, none twice)" "7 0" "$(grep -o 'cua22.batch=b[0-9]*' "$T/r2.args" | sort -u | wc -l) $(grep -o 'cua22.batch=b[0-9]*' "$T/r2.args" | sort | uniq -d | wc -l)"
fi

# ---------------------------------------------------------------------------------------------------------------
if want ctl; then section "ctl/gcp_vms: default from hosts.conf, cap, scale-down, park"
  make_meta "$T/meta21.json" 21        # 3 batches of 7 tasks: enough tasks for 6 VMs (the worker never boots more VMs than tasks)
  S make_queue.sh r3 "$T/meta21.json" 7 --shuffle none > /dev/null 2>&1
  FAKE_TASK_SECS=2 R worker_remote.sh r3 fakeP --host gcp $SRV_W --poll 2 > "$T/r3.log" 2>&1 & W=$!
  wait_for 20 "r3: first batch runs with the host default (4 from hosts.conf)" grep -q 'vms=4' "$CUA22_RUNS/r3/claims/b000/owner"
  S ctl.sh r3 gcp 99 > /dev/null 2>&1
  wait_for 30 "r3: b001 claimed" test -f "$CUA22_RUNS/r3/claims/b001/owner"
  eq "r3: ctl 99 is clamped to the cap (6) at the boundary" 6 "$(grep -o 'vms=[0-9]*' "$CUA22_RUNS/r3/claims/b001/owner" | cut -d= -f2)"
  grep -q "exceeds the machine cap 6" "$T/r3.log"; eq "r3: clamp is logged" 0 $?
  S ctl.sh r3 gcp 2 > /dev/null 2>&1
  wait_for 30 "r3: b002 claimed with the new count" 'grep -q "vms=2" "$CUA22_RUNS/r3/claims/b002/owner"'
  S ctl.sh r3 gcp exit > /dev/null 2>&1
  wait $W; eq "r3: exit at the boundary" 0 $?
  eq "r3: vms per batch recorded 4,6,2" "b000:4 b001:6 b002:2 " "$(done_vms r3)"
fi

# ---------------------------------------------------------------------------------------------------------------
if want drain; then section "drain.sh <run> gcp: runner stopped by PID file on the box, only our containers removed"
  S make_queue.sh r4 "$T/meta14.json" 6 --shuffle none > /dev/null 2>&1
  "$DOCKER" run -d happysixd/osworld-docker > "$T/foreign.id"                                     # foreign OSWorld container on the box
  "$DOCKER" run -d --label cua22.managed=1 --label cua22.run=r4 --label cua22.machine=server happysixd/osworld-docker > "$T/srvc.id"
  bash -c 'exec -a "fake_runner.sh decoy r4 b000" sleep 600' & DECOY=$!
  FAKE_TASK_SECS=8 R worker_remote.sh r4 fakeP 3 --host gcp $SRV_W --no-foreign-guard --poll 2 > "$T/r4.log" 2>&1 & W=$!
  wait_for 30 "r4: runner started on the box" 'test -s "$BOXRUNS/r4/rstate/gcp.b000/runner.pid"'
  RP=$(box_pid r4 b000); WP=$(state_of "$CUA22_RUNS/r4/worker_gcp.state" worker_pid)
  eq "r4: state file marks the remote mode" ssh "$(state_of "$CUA22_RUNS/r4/worker_gcp.state" rmode)"
  [ "$(sid_of "$RP")" != "$(sid_of "$WP")" ]; eq "r4: runner is detached (own session; ssh hangup cannot reach it)" 0 $?
  wait_for 10 "r4: 3 labelled gcp containers" 'test "$(n_gcp_containers)" = 3'
  wait_for 40 "r4: first wave finished and pulled while the batch runs" 'test "$(n_results r4)" -ge 3'
  S drain.sh r4 gcp --wait 90 > "$T/r4.drain.log" 2>&1; eq "r4: drain.sh exit code" 0 $?
  eq "r4: runner pid $RP gone" no "$(kill -0 "$RP" 2>/dev/null && echo yes || echo no)"
  eq "r4: no gcp-labelled container left" 0 "$(n_gcp_containers)"
  eq "r4: foreign container untouched" 1 "$("$DOCKER" ps -aq | grep -cF "$(cat "$T/foreign.id")")"
  eq "r4: server-labelled container of the same run untouched" 1 "$("$DOCKER" ps -aq | grep -cF "$(cat "$T/srvc.id")")"
  eq "r4: decoy process (cmdline mentions fake_runner.sh) alive" yes "$(kill -0 $DECOY 2>/dev/null && echo yes || echo no)"
  eq "r4: worker alive and parked" parked "$(state_of "$CUA22_RUNS/r4/worker_gcp.state" phase)"
  eq "r4: claim released, no done" "no no" "$([ -d "$CUA22_RUNS/r4/claims/b000" ] && echo yes || echo no) $([ -e "$CUA22_RUNS/r4/done/b000" ] && echo yes || echo no)"
  n_fin=$(n_results r4); [ "$n_fin" -ge 3 ]; eq "r4: finished tasks kept on the server ($n_fin)" 0 $?
  grep -q "DRAIN b000" "$CUA22_RUNS/r4/events.log"; eq "r4: DRAIN in events.log" 0 $?
  S ctl.sh r4 gcp 3 > /dev/null 2>&1
  wait_for 60 "r4: everything finishes after resume (only unfinished tasks re-run)" 'test "$(n_results r4)" = 14'
  S ctl.sh r4 gcp exit > /dev/null 2>&1; wait $W
  kill $DECOY 2>/dev/null; "$DOCKER" rm -f "$(cat "$T/foreign.id")" "$(cat "$T/srvc.id")" > /dev/null
fi

# ---------------------------------------------------------------------------------------------------------------
if want orphan; then section "worker killed (kill -9): runner survives on the box, drain.sh cleans up from the state file"
  S make_queue.sh r5 "$T/meta14.json" 6 --shuffle none > /dev/null 2>&1
  FAKE_TASK_SECS=8 R worker_remote.sh r5 fakeP 3 --host gcp $SRV_W --no-foreign-guard > "$T/r5.log" 2>&1 & W=$!
  wait_for 30 "r5: runner started" 'test -s "$BOXRUNS/r5/rstate/gcp.b000/runner.pid"'
  RP=$(box_pid r5 b000); WP=$(state_of "$CUA22_RUNS/r5/worker_gcp.state" worker_pid)
  kill -KILL "$WP"; sleep 1; wait $W 2>/dev/null
  eq "r5: runner still alive on the box (no SIGHUP / worker-death coupling)" yes "$(kill -0 "$RP" 2>/dev/null && echo yes || echo no)"
  eq "r5: 3 containers still there" 3 "$(n_gcp_containers)"
  S drain.sh r5 gcp > "$T/r5.drain.log" 2>&1; eq "r5: drain.sh exit code" 0 $?
  eq "r5: runner killed by PID file" no "$(kill -0 "$RP" 2>/dev/null && echo yes || echo no)"
  eq "r5: its lanes are gone too" 0 "$(ps -eo pid=,ppid= | awk -v r="$RP" '$2==r' | wc -l)"
  eq "r5: containers removed by label" 0 "$(n_gcp_containers)"
  eq "r5: claim released" no "$([ -d "$CUA22_RUNS/r5/claims/b000" ] && echo yes || echo no)"
  # a runner that ignores SIGTERM needs SIGKILL (remote_ctl stop escalates by pid)
  FAKE_IGNORE_TERM=1 FAKE_TASK_SECS=30 CUA22_KILL_GRACE=3 R worker_remote.sh r5 fakeP 3 --host gcp $SRV_W --no-foreign-guard > "$T/r5b.log" 2>&1 & W=$!
  wait_for 30 "r5: restarted, runner up" 'test -s "$BOXRUNS/r5/rstate/gcp.b000/runner.pid"'
  RP=$(box_pid r5 b000)
  S drain.sh r5 gcp --exit --wait 60 > "$T/r5c.log" 2>&1
  eq "r5: SIGTERM-ignoring runner on the box killed" no "$(kill -0 "$RP" 2>/dev/null && echo yes || echo no)"
  wait $W; eq "r5: --exit made the worker exit" 0 $?
  eq "r5: containers gone" 0 "$(n_gcp_containers)"
fi

# ---------------------------------------------------------------------------------------------------------------
if want preempt; then section "Spot preemption: box vanishes mid-batch -> claim released, another machine takes the batch, box recovers"
  S make_queue.sh r6 "$T/meta14.json" 7 --shuffle none > /dev/null 2>&1; good_memwatch
  export FAKE_BOX_DOWN_FILE=$T/box_down
  CUA22_BOX_DOWN_SECS=6 CUA22_SYNC_EVERY=3 FAKE_TASK_SECS=8 R worker_remote.sh r6 fakeP 3 --host gcp $SRV_W --no-foreign-guard --poll 2 > "$T/r6.log" 2>&1 & W=$!
  wait_for 30 "r6: runner started" 'test -s "$BOXRUNS/r6/rstate/gcp.b000/runner.pid"'
  wait_for 40 "r6: first wave (3 tasks) synced to the server" 'test "$(n_results r6)" -ge 3'
  before=$(n_results r6)
  RP=$(box_pid r6 b000)
  # the VM dies: every process of the runner tree is gone, containers are left behind, ssh fails
  kill -KILL $(bash -c "source $ORCH/lib/common.sh; descendants $RP") "$RP" 2>/dev/null
  touch "$FAKE_BOX_DOWN_FILE"
  wait_for 40 "r6: claim of b000 released after the box was unreachable for BOX_DOWN_SECS" '! test -d "$CUA22_RUNS/r6/claims/b000"'
  grep -q "BOX-LOST b000" "$CUA22_RUNS/r6/events.log"; eq "r6: BOX-LOST in events.log" 0 $?
  eq "r6: no done mark for the lost batch" no "$([ -e "$CUA22_RUNS/r6/done/b000" ] && echo yes || echo no)"
  wait_for 20 "r6: worker phase box_down" grep -q phase=box_down "$CUA22_RUNS/r6/worker_gcp.state"
  [ "$(n_results r6)" -ge "$before" ]; eq "r6: results synced before the loss stay valid ($before)" 0 $?
  # another machine takes the released batch
  FAKE_TASK_SECS=1 S worker_server.sh r6 fakeP 3 --no-vllm-check --no-foreign-guard --once > "$T/r6s.log" 2>&1
  grep -q "machine=server" "$CUA22_RUNS/r6/done/b000"; eq "r6: the server worker finished the released batch b000" 0 $?
  [ "$(n_gcp_containers)" -ge 1 ]; eq "r6: containers of the dead runner still there (box was unreachable): $(n_gcp_containers)" 0 $?
  rm -f "$FAKE_BOX_DOWN_FILE"         # the box is restarted
  wait_for 60 "r6: gcp recovered and finished b001" 'test -e "$CUA22_RUNS/r6/done/b001"'
  grep -q "BOX-RECOVER" "$CUA22_RUNS/r6/events.log"; eq "r6: BOX-RECOVER in events.log" 0 $?
  eq "r6: leftover containers of the dead runner removed" 0 "$(n_gcp_containers)"
  eq "r6: all 14 tasks finished" 14 "$(n_results r6)"
  grep -q "machine=gcp" "$CUA22_RUNS/r6/done/b001"; eq "r6: b001 done by gcp" 0 $?
  S ctl.sh r6 gcp exit > /dev/null 2>&1; wait $W
  unset FAKE_BOX_DOWN_FILE
  # box down at start: no claim, wait, then start
  S make_queue.sh r7 "$T/meta14.json" 7 --shuffle none > /dev/null 2>&1
  export FAKE_BOX_DOWN_FILE=$T/box_down2; touch "$FAKE_BOX_DOWN_FILE"
  FAKE_TASK_SECS=1 R worker_remote.sh r7 fakeP 3 --host gcp $SRV_W --no-foreign-guard --poll 1 > "$T/r7.log" 2>&1 & W=$!
  wait_for 20 "r7: box down at start -> phase box_down, nothing claimed" 'grep -q phase=box_down "$CUA22_RUNS/r7/worker_gcp.state" && test -z "$(ls "$CUA22_RUNS/r7/claims")"'
  rm -f "$FAKE_BOX_DOWN_FILE"
  wait $W; eq "r7: worker runs once the box answers" 14 "$(n_results r7)"
  unset FAKE_BOX_DOWN_FILE
fi

# ---------------------------------------------------------------------------------------------------------------
if want gates; then section "box gates: model served through the tunnel, foreign containers on the box, unusable box"
  S make_queue.sh r8 "$T/meta14.json" 7 > /dev/null 2>&1
  mkdir -p "$T/www/v1"; echo '{"object":"list","data":[{"id":"EvoCUA"}]}' > "$T/www/v1/models"
  python3 -m http.server 18998 --bind 127.0.0.1 --directory "$T/www" > /dev/null 2>&1 & HTTP=$!
  sleep 1
  CUA22_BOX_VLLM_URL=http://127.0.0.1:18998/v1 CUA22_VLLM_MAX_WAIT=4 R worker_remote.sh r8 fakeP 3 --host gcp --no-foreign-guard --poll 2 > "$T/r8.log" 2>&1
  eq "r8: wrong model on the tunnel -> gives up with rc 3 before claiming" 3 $?
  grep -q "not 'fakeP'" "$T/r8.log"; eq "r8: message names the served model" 0 $?
  eq "r8: nothing claimed" 0 "$(ls "$CUA22_RUNS/r8/claims" | wc -l)"
  echo '{"object":"list","data":[{"id":"fakeP"}]}' > "$T/www/v1/models"
  for i in 1 2 3; do "$DOCKER" run -d happysixd/osworld-docker >> "$T/foreign.ids"; done
  S make_queue.sh r9 "$T/meta14.json" 7 > /dev/null 2>&1
  : > "$T/r9.args"
  CUA22_BOX_VLLM_URL=http://127.0.0.1:18998/v1 FAKE_LOG_ARGS=$T/r9.args R worker_remote.sh r9 fakeP 6 --host gcp > "$T/r9.log" 2>&1
  grep -q "limiting to 3 VM" "$T/r9.log"; eq "r9: 3 foreign containers on the box (cap 6) -> limited to 3 VMs" 0 $?
  eq "r9: the runner on the box was started with 3" 3 "$(awk '{print $4}' "$T/r9.args" | sort -u | tr '\n' ' ' | sed 's/ $//')"
  for id in $(cat "$T/foreign.ids"); do "$DOCKER" rm -f "$id" > /dev/null; done
  kill $HTTP 2>/dev/null
fi

# ---------------------------------------------------------------------------------------------------------------
if want dry; then section "--dry-run on the remote role writes nothing, anywhere"
  S make_queue.sh r10 "$T/meta14.json" 7 > /dev/null 2>&1
  b1=$(cd "$CUA22_RUNS/r10" && find . | sort | md5sum); b2=$(cd "$FAKE_BOX_HOME" && find . 2>/dev/null | sort | md5sum)
  R worker_remote.sh r10 fakeP 3 --host gcp --dry-run --no-vllm-check > "$T/r10.log" 2>&1; eq "r10: dry-run rc" 0 $?
  grep -q "box probe: ssh=ok" "$T/r10.log"; eq "r10: probes the box (read-only)" 0 $?
  grep -q "would run" "$T/r10.log"; eq "r10: prints the runner command" 0 $?
  eq "r10: queue host tree unchanged" "$b1" "$(cd "$CUA22_RUNS/r10" && find . | sort | md5sum)"
  eq "r10: box tree unchanged (no code sync, no state dir)" "$b2" "$(cd "$FAKE_BOX_HOME" && find . 2>/dev/null | sort | md5sum)"
fi

# ---------------------------------------------------------------------------------------------------------------
if want general; then section "general worker: any run / preset, K samples, generated-task configs synced to the box, custom runner"
  make_meta "$T/meta6.json" 6
  # (a) another preset with K=2 samples: result sub-dirs s0/s1 on the box and on the server
  S make_queue.sh g1 "$T/meta6.json" 3 --shuffle none --samples 2 --preset qwen3.5-4b > /dev/null 2>&1
  R worker_remote.sh g1 qwen3.5-4b 3 --host gcp $SRV_W > "$T/g1.log" 2>&1; eq "g1: worker exit code" 0 $?
  eq "g1: 12 results (6 tasks x 2 samples) keyed by preset and sample on the server" 12 "$(find "$CUA22_RUNS/g1/results/s0" "$CUA22_RUNS/g1/results/s1" -path '*/pyautogui/screenshot/qwen3.5-4b/*' -name result.txt | wc -l)"
  eq "g1: and on the box" 12 "$(find "$BOXRUNS/g1/results" -name result.txt | wc -l)"
  R worker_remote.sh g1 holo4-27b 3 --host gcp $SRV_W > "$T/g1b.log" 2>&1; eq "g1: the run is bound to its preset (other preset refused, rc 2)" 2 $?
  # (b) generated tasks: task-config tree on the server -> box gets a synced copy, runner gets --test_config_base_dir <box path>
  mkdir -p "$T/tcfg/examples/os" "$T/tcfg/examples/chrome"; echo '{"id":"t01","instruction":"x"}' > "$T/tcfg/examples/os/t01.json"
  S make_queue.sh g2 "$T/meta6.json" 6 --shuffle none --task-config-dir "$T/tcfg" > /dev/null 2>&1
  eq "g2: ctl/task_config_dir recorded" "$T/tcfg" "$(cat "$CUA22_RUNS/g2/ctl/task_config_dir")"
  : > "$T/g2.args"
  FAKE_LOG_ARGS=$T/g2.args R worker_remote.sh g2 fakeP 3 --host gcp $SRV_W > "$T/g2.log" 2>&1; eq "g2: remote worker exit code" 0 $?
  check "g2: task configs synced to the box" test -f "$BOXRUNS/g2/taskcfg/examples/os/t01.json"
  grep -q -- "--test_config_base_dir $BOXRUNS/g2/taskcfg" "$T/g2.args"; eq "g2: runner on the box got --test_config_base_dir <box path>" 0 $?
  S make_queue.sh g3 "$T/meta6.json" 6 --shuffle none --task-config-dir "$T/tcfg" > /dev/null 2>&1; good_memwatch
  : > "$T/g3.args"
  FAKE_LOG_ARGS=$T/g3.args S worker_server.sh g3 fakeP 3 --no-vllm-check --no-foreign-guard > "$T/g3.log" 2>&1
  grep -q -- "--test_config_base_dir $T/tcfg" "$T/g3.args"; eq "g3: a local role passes the server path through unchanged" 0 $?
  # (c) a different runner script (any script taking <preset> <meta> <resdir> <vms> [extra])
  printf '#!/usr/bin/env bash\necho custom >> "%s/custom.marker"\nexec bash "%s/tests/fake_runner.sh" "$@"\n' "$T" "$ORCH" > "$T/myrunner.sh"; chmod +x "$T/myrunner.sh"
  S make_queue.sh g4 "$T/meta6.json" 6 > /dev/null 2>&1
  R worker_remote.sh g4 fakeP 2 --host gcp $SRV_W --runner "$T/myrunner.sh" > "$T/g4.log" 2>&1; eq "g4: worker exit code" 0 $?
  check "g4: the custom runner ran on the box" test -s "$T/custom.marker"
  eq "g4: results" 6 "$(n_results g4)"
  # (e) fewer tasks than VMs: only as many VMs as tasks are booted (and recorded)
  echo '{"os":["a1","a2"]}' > "$T/meta2.json"; S make_queue.sh g6 "$T/meta2.json" 2 > /dev/null 2>&1; : > "$T/g6.args"
  FAKE_LOG_ARGS=$T/g6.args R worker_remote.sh g6 fakeP 8 --host gcp $SRV_W > "$T/g6.log" 2>&1
  eq "g6: 2 tasks, 8 requested -> runner started with 2 VMs" 2 "$(awk '{print $4}' "$T/g6.args" | head -1)"
  eq "g6: done/ records vms=2" "b000:2 " "$(done_vms g6)"
  # (d) extra runner args after --
  : > "$T/g5.args"; S make_queue.sh g5 "$T/meta6.json" 6 > /dev/null 2>&1
  FAKE_LOG_ARGS=$T/g5.args R worker_remote.sh g5 fakeP 2 --host gcp $SRV_W -- --max_steps 30 --temperature 0.6 > "$T/g5.log" 2>&1
  grep -q -- "--max_steps 30 --temperature 0.6" "$T/g5.args"; eq "g5: extra runner args reach the runner on the box" 0 $?
fi

# ---------------------------------------------------------------------------------------------------------------
if want tunnel; then section "reverse tunnel supervisor (tunnel.sh): restart on ssh death, on failed health, box down, stop by PID"
  export FAKE_TUNNEL_PIDS=$T/tunnel.pids; : > "$FAKE_TUNNEL_PIDS"
  export CUA22_TUNNEL_CHECK_EVERY=1 CUA22_TUNNEL_SETTLE=1 CUA22_TUNNEL_NO_LOCAL_CHECK=1 CUA22_TUNNEL_MAXFAIL=2
  export CUA22_TUNNEL_HEALTH_CMD="test -e $T/tunnel_ok"; touch "$T/tunnel_ok"
  export FAKE_BOX_DOWN_FILE=$T/box_down_t                  # absent now; created later to simulate a preempted box
  export HOME_SAVE=$HOME HOME=$T/home; mkdir -p "$HOME"
  env CUA22_ROLE=server bash "$ORCH/tunnel.sh" gcp > "$T/tunnel.log" 2>&1 & TW=$!
  wait_for 15 "t: supervisor up, ssh -N started" 'grep -q "status=up" "$HOME/.cua22/tunnel_gcp.state"'
  SP=$(awk '{print $1}' "$HOME/.cua22/tunnel_gcp.pid"); S1=$(grep -o 'ssh_pid=[0-9]*' "$HOME/.cua22/tunnel_gcp.state" | cut -d= -f2)
  eq "t: ssh -N is a child of the supervisor" "$SP" "$(ps -o ppid= -p "$S1" | tr -d ' ')"
  env CUA22_ROLE=server bash "$ORCH/tunnel.sh" gcp > "$T/tunnel2.log" 2>&1; eq "t: a second supervisor is refused (rc 4)" 4 $?
  kill -KILL "$S1"
  wait_for 20 "t: ssh -N killed -> restarted with a new pid" 'S2=$(grep -o "ssh_pid=[0-9]*" "$HOME/.cua22/tunnel_gcp.state" | cut -d= -f2); [ -n "$S2" ] && [ "$S2" != "'$S1'" ] && kill -0 "$S2"'
  S2=$(grep -o 'ssh_pid=[0-9]*' "$HOME/.cua22/tunnel_gcp.state" | cut -d= -f2)
  rm -f "$T/tunnel_ok"           # tunnel is up but traffic does not flow
  wait_for 25 "t: failed health checks -> tunnel restarted" 'grep -q "restarting the tunnel" "$T/tunnel.log"'
  touch "$T/tunnel_ok"
  wait_for 15 "t: healthy again" 'grep -q "status=up" "$HOME/.cua22/tunnel_gcp.state"'
  S3=$(grep -o 'ssh_pid=[0-9]*' "$HOME/.cua22/tunnel_gcp.state" | cut -d= -f2)
  touch "$FAKE_BOX_DOWN_FILE"; kill -KILL "$S3"
  wait_for 25 "t: box down (preempted) -> supervisor waits, does not spin" 'grep -q "status=box_down" "$HOME/.cua22/tunnel_gcp.state"'
  rm -f "$FAKE_BOX_DOWN_FILE"
  wait_for 40 "t: box back -> tunnel re-established" 'grep -q "status=up" "$HOME/.cua22/tunnel_gcp.state"'
  S4=$(grep -o 'ssh_pid=[0-9]*' "$HOME/.cua22/tunnel_gcp.state" | cut -d= -f2)
  # decoys: an unrelated process whose cmdline looks like the tunnel must survive `stop`
  bash -c 'exec -a "ssh -N -R 127.0.0.1:18080:127.0.0.1:8080 decoy" sleep 600' & DEC=$!
  env CUA22_ROLE=server bash "$ORCH/tunnel.sh" gcp stop > "$T/tunnel3.log" 2>&1
  wait $TW 2>/dev/null
  eq "t: stop killed the supervisor" no "$(kill -0 "$SP" 2>/dev/null && echo yes || echo no)"
  eq "t: ... and its ssh -N" no "$(kill -0 "$S4" 2>/dev/null && echo yes || echo no)"
  eq "t: look-alike decoy untouched" yes "$(kill -0 $DEC 2>/dev/null && echo yes || echo no)"
  kill $DEC 2>/dev/null
  export HOME=$HOME_SAVE; unset FAKE_TUNNEL_PIDS FAKE_BOX_DOWN_FILE
fi

summary
