#!/usr/bin/env bash
# Stand-in for the box's cua22_scripts/run_cua22_agent.sh: <preset> <meta_json> <result_dir> <num_envs> [extra...]
# Same contract as the real one for the holo presets: cd $OSWORLD_DIR, exec "${RUNNER_PY:-scripts/python/run_multienv_holo.py}"
# (python3 instead of the venv). FAKE_IGNORE_RUNNER_PY=1 behaves like a preset that sets its own RUNNER_PY (bash presets).
# FAKE_LOG_ARGS=file: one line per runner (args, labels, RUNNER_PY). FAKE_FEED_TICK -> CUA22_FEED_TICK (feed runner poll).
PRESET=$1 META=$2 OUT=$3 N=$4; shift 4
[ -n "${FAKE_LOG_ARGS:-}" ] && echo "$PRESET $META $OUT $N $*  labels=${CUA22_CONTAINER_LABELS:-} runner_py=${RUNNER_PY:-}" >> "$FAKE_LOG_ARGS"
[ "${FAKE_IGNORE_RUNNER_PY:-0}" = 1 ] && RUNNER_PY=scripts/python/run_multienv_holo.py
export CUA22_FEED_TICK=${FAKE_FEED_TICK:-0.5}
cd "${OSWORLD_DIR:?}" || exit 2
exec python3 "${RUNNER_PY:-scripts/python/run_multienv_holo.py}" --agent holo --model "$PRESET" \
  --test_all_meta_path "$META" --result_dir "$OUT" --num_envs "$N" "$@"
