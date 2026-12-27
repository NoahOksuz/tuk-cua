#!/usr/bin/env bash
# One protocol-P run on OSWorld-Verified (test_nogdrive, 360 tasks): GUI-only (no shell, no a11y tree, no APIs),
# 50 steps, one model response per step, temperature 0.8 (Holo defaults: top_p 0.95, top_k 20, thinking on,
# last 3 screenshots), no forced final action at the step cap, infeasible marker accepted anywhere in the answer.
# Run it 3 times (RUN=1,2,3) and score all three with score_p.py.
#   OSWORLD_DIR=/path/to/OSWorld MODEL=tuk-cua-4B OPENAI_BASE_URL=http://127.0.0.1:8000/v1 RUN=1 bash eval/run_protocol_p.sh
set -euo pipefail
OSW=${OSWORLD_DIR:?set OSWORLD_DIR (after eval/osworld/install.sh)}
MODEL=${MODEL:-tuk-cua-4B}; RUN=${RUN:-1}; NUM_ENVS=${NUM_ENVS:-4}
OUT=${OUT:-$PWD/results/protocol_p/run$RUN}
export OPENAI_BASE_URL=${OPENAI_BASE_URL:-http://127.0.0.1:8000/v1} OPENAI_API_KEY=${OPENAI_API_KEY:-local}
cd "$OSW"
exec "${PYTHON:-python}" scripts/python/run_multienv_holo.py --agent holo --model "$MODEL" \
  --provider_name docker --headless --max_steps 50 --sleep_after_execution 5 \
  --settle_after_reset 60 --settle_before_eval 20 \
  --final_step_policy none --infeasible_rule h_marker_anywhere \
  --test_all_meta_path evaluation_examples/test_nogdrive.json --test_config_base_dir evaluation_examples \
  --result_dir "$OUT" --num_envs "$NUM_ENVS" "$@"
