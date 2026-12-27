#!/usr/bin/env bash
# Create the training venv (Python 3.12, torch 2.14.0+cu130) from the pinned lock. Same pins on laptop and server.
# Usage: VENV=~/cua22/envs/train bash env/setup_train_env.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
VENV=${VENV:?set VENV}
PY=${PY:-python3.12}
if command -v uv >/dev/null; then
  uv venv --python 3.12 --allow-existing "$VENV"; PIP="uv pip install --python $VENV/bin/python"; UVMODE=1
else
  "$PY" -m venv "$VENV"; "$VENV/bin/pip" install -q --upgrade pip; PIP="$VENV/bin/pip install --no-cache-dir"
fi
$PIP torch==2.14.0 torchvision==0.29.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
$PIP -r "$HERE/requirements-train.lock.txt" --extra-index-url https://download.pytorch.org/whl/cu130 $( [ -n "${UVMODE:-}" ] && echo --index-strategy unsafe-best-match )
# causal-conv1d: our sm_120 wheel (env/build_causal_conv1d.sh); rebuild there if the wheel is missing
$PIP --no-deps "$HERE"/wheels/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
"$VENV/bin/python" -c "import torch, transformers, vllm, fla, causal_conv1d, peft, trl, bitsandbytes, torchao; print('ok', torch.__version__, transformers.__version__, vllm.__version__)"
