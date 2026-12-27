#!/usr/bin/env bash
# Stand-in for run_cua22_agent.sh: <preset> <meta_json> <result_dir> <num_envs> [extra...]
# Writes fake result dirs (agent_steps.jsonl, step png stub, result.txt last, summary.json), creates labelled fake
# containers through $DOCKER (labels come from CUA22_CONTAINER_LABELS exactly like the real sitecustomize shim does),
# resumes (skips tasks with result.txt), handles SIGTERM like the real runner (terminates its lanes).
# Knobs: FAKE_TASK_SECS (default 1), FAKE_FAIL_TASKS=id1,id2 (no result.txt written), FAKE_CRASH=1 (exit 1 at once), FAKE_CRASH=rc0 (exit 0 at once, nothing done),
#        FAKE_LEAK_ON_TERM=1 (leave containers behind when terminated), FAKE_IGNORE_TERM=1 (needs SIGKILL),
#        FAKE_SCORE (default 1.0), FAKE_LOG_ARGS=file (append argv).
PRESET=$1 META=$2 OUT=$3 N=$4; shift 4
[ -n "${FAKE_LOG_ARGS:-}" ] && echo "$PRESET $META $OUT $N $*  labels=${CUA22_CONTAINER_LABELS:-}" >> "$FAKE_LOG_ARGS"
[ "${FAKE_CRASH:-0}" = 1 ] && { echo "fake runner: crash" >&2; exit 1; }
[ "${FAKE_CRASH:-0}" = rc0 ] && { echo "fake runner: no VM came up, exiting 0" >&2; exit 0; }
SECS=${FAKE_TASK_SECS:-1}
MODEL=$PRESET; EXTRA=("$@")
for ((a = 0; a < ${#EXTRA[@]}; a++)); do
  case ${EXTRA[$a]} in --model) MODEL=${EXTRA[$((a + 1))]} ;; --fake-slow) SECS=5 ;; esac
done
MODEL_DIR=$OUT/pyautogui/screenshot/$MODEL
mkdir -p "$MODEL_DIR"
mapfile -t TASKS < <(python3 - "$META" <<'PY'
import json, sys
for d, ids in json.load(open(sys.argv[1])).items():
    for i in ids: print(d + " " + i)
PY
)
LANES=()
terminate() {
  for p in "${LANES[@]}"; do kill "$p" 2>/dev/null; done
  exit 0
}
[ "${FAKE_IGNORE_TERM:-0}" = 1 ] && trap '' TERM || trap terminate TERM INT
lane() {  # lane IDX
  local idx=$1 cid t d i dir labels=() l
  IFS=',' read -ra L <<<"${CUA22_CONTAINER_LABELS:-}"
  [ "${FAKE_NO_LABELS:-0}" = 1 ] && L=()
  for l in "${L[@]}"; do [ -n "$l" ] && labels+=(--label "$l"); done
  cid=$("${DOCKER:-docker}" run -d "${labels[@]}" happysixd/osworld-docker)
  [ "${FAKE_LEAK_ON_TERM:-0}" = 1 ] || trap '"${DOCKER:-docker}" rm -f -v "$cid" >/dev/null 2>&1; exit 0' TERM
  for ((t = idx; t < ${#TASKS[@]}; t += N)); do
    read -r d i <<<"${TASKS[$t]}"
    dir=$MODEL_DIR/$d/$i
    [ -f "$dir/result.txt" ] && continue
    rm -rf "$dir"; mkdir -p "$dir"
    if [ -n "${FAKE_FIXTURE_DIR:-}" ]; then   # real-shaped dir produced by the real HoloAgent (tests/fixtures)
      cp -r "$FAKE_FIXTURE_DIR"/. "$dir"/; rm -f "$dir/result.txt" "$dir/summary.json.keep"
    else
      echo '{"step":1,"fake":true}' > "$dir/agent_steps.jsonl"; : > "$dir/step_0_initial.png"
    fi
    for ((k = 0; k < SECS * 5; k++)); do sleep 0.2; done
    case ",${FAKE_FAIL_TASKS:-}," in *",$i,"*) echo "fake: task $i raised" >&2; continue ;; esac
    case ",${FAKE_FAIL_ONCE_IDS:-}," in
      *",$i,"*) if [ ! -e "${FAKE_FAIL_MARK_DIR:-/nonexistent}/$i" ]; then touch "${FAKE_FAIL_MARK_DIR:-/tmp}/$i"; echo "fake: task $i raised (once)" >&2; continue; fi ;;
    esac
    if [ -z "${FAKE_FIXTURE_DIR:-}" ]; then echo "{\"task_id\":\"$i\",\"result\":${FAKE_SCORE:-1.0}}" > "$dir/summary.json"; fi
    echo "${FAKE_SCORE:-1.0}" > "$dir/result.txt"
  done
  "${DOCKER:-docker}" rm -f -v "$cid" >/dev/null 2>&1
}
for ((x = 0; x < N; x++)); do lane "$x" & LANES+=($!); done
wait
exit 0
