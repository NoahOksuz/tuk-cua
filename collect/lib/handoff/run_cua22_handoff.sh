#!/usr/bin/env bash
# Usage: run_cua22_handoff.sh <preset> <meta_json> <result_dir> <num_envs> [extra runner args...]
# P3 mixed-policy (handoff) runner (2026-12-07, NEW file; run_cua22_agent.sh is unchanged). Lives in orchestrate
# lib/handoff/, so every worker's box_sync_code puts it on the box at $HOME/cua22/vmhost/orchestrate/lib/handoff/.
#   <preset>  only the worker's endpoint gate uses it (the TEACHER's served name, e.g. holo4-27b): the box's
#             hosts.conf alias vllm= URL (OPENAI_BASE_URL) is the teacher endpoint by default.
#   student endpoint: --handoff_student_url (batch opts / episode block) or $CUA22_STUDENT_URL.
# Defaults: Holo loop (holo agent settings T 0.8 / top_p 0.95 / top_k 20 / thinking / 3 images, = holo4-27b and
# holo-3.1-4b presets), protocol P (final_step_policy none, infeasible_rule h_marker_anywhere), 50-step total cap,
# results keyed by --model handoff. Batch extra args (settles, --model, endpoints) come after and win.
# Rolling worker (worker_remote_v2.sh, CUA22_ROLLING_PRESET_OK=1 CUA22_ROLLING_RUNNER_OK=1): RUNNER_PY is
# lib/feed_runner.py; we point its CUA22_FEED_TARGET at run_multienv_handoff.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRESET=$1 META=$2 OUT=$3 N=$4; shift 4
cd "${OSWORLD_DIR:-$HOME/cua22/OSWorld}"
export OSWORLD_DIR="$PWD"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:18082/v1}" OPENAI_API_KEY="${OPENAI_API_KEY:-local}"
export CUA22_TEACHER_URL="${CUA22_TEACHER_URL:-$OPENAI_BASE_URL}"
PY="${PYTHON:-../envs/osworld/bin/python}"
ARGS=(--agent holo --model handoff --handoff_teacher_model "$PRESET"
      --final_step_policy none --infeasible_rule h_marker_anywhere
      --provider_name docker --headless --max_steps 50 --sleep_after_execution 5
      --test_all_meta_path "$META" --result_dir "$OUT" --num_envs "$N")
if [ -n "${RUNNER_PY:-}" ]; then
  export CUA22_FEED_TARGET="$HERE/run_multienv_handoff.py"
  exec "$PY" "$RUNNER_PY" "${ARGS[@]}" "$@"
fi
exec "$PY" "$HERE/run_multienv_handoff.py" "${ARGS[@]}" "$@"
