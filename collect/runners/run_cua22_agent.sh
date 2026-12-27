#!/usr/bin/env bash
# Usage: run_cua22_agent.sh <preset> <meta_json> <result_dir> <num_envs> [extra runner args...]
# Server-side OSWorld run for the cua22 baselines (same env settings as run_evocua.sh:
# docker provider, headless, max_steps 50, sleep_after_execution 5, 60 s / 20 s settles).
# Presets (model served by the matching serve_*.sh; teacher on :18082, student forward on :18081):
#   holo4-27b      teacher   (H loop: T=0.8, thinking on, 3 images, answer tool)
#   holo-3.1-4b    student
#   holo-3.1-0.8b  student
#   qwen3.5-4b     control   (Qwen3.5 card, thinking mode for VL: T=0.6 top_p=0.95 top_k=20)
#   qwen3.5-0.8b   control   (0.8B default non-thinking, card VL settings: T=0.7 top_p=0.8 top_k=20 presence 1.5)
#   holo4-27b-bash, holo-3.1-4b-bash   hybrid probe: the base preset + the `shell` tool, protocol P settings
#                  (final_step_policy none, infeasible_rule h_marker_anywhere). Requests go to the base model name
#                  (served by the usual serve_*.sh); results are keyed by the preset name. Runner:
#                  mm_agents/holo/run_multienv_holo_shell.py (wraps run_multienv_holo.py). Workers: --no-vllm-check
#                  (the runner checks the endpoint itself).
# Override the endpoint with OPENAI_BASE_URL (the laptop uses http://127.0.0.1:18080/v1).
set -euo pipefail
PRESET=$1 META=$2 OUT=$3 N=$4; shift 4
case "$PRESET" in
  holo4-27b|holo-3.1-4b|holo-3.1-0.8b) ARGS=(--agent holo --model "$PRESET") ;;
  qwen3.5-4b)   ARGS=(--agent qwen35 --model qwen3.5-4b) ;;
  qwen3.5-0.8b) ARGS=(--agent qwen35 --model qwen3.5-0.8b --enable_thinking false
                      --temperature 0.7 --top_p 0.8 --top_k 20 --presence_penalty 1.5) ;;
  holo4-27b-bash|holo-3.1-4b-bash) ARGS=(--agent holo --model "$PRESET" --served_model "${PRESET%-bash}"
                --enable_shell true --final_step_policy none --infeasible_rule h_marker_anywhere)
                RUNNER_PY=mm_agents/holo/run_multienv_holo_shell.py ;;
  *) echo "unknown preset $PRESET" >&2; exit 2 ;;
esac
cd "${OSWORLD_DIR:-$HOME/cua22/OSWorld}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:18082/v1}" OPENAI_API_KEY="${OPENAI_API_KEY:-local}"
PY="${PYTHON:-../envs/osworld/bin/python}"
exec "$PY" "${RUNNER_PY:-scripts/python/run_multienv_holo.py}" "${ARGS[@]}" \
  --provider_name docker --headless --max_steps 50 --sleep_after_execution 5 \
  --test_all_meta_path "$META" --result_dir "$OUT" --num_envs "$N" "$@"
