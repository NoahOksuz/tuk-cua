#!/usr/bin/env bash
# Serve Holo-3.1-4B (or -9B) with a tuk-cua LoRA adapter through vLLM's OpenAI-compatible API, with the flags we used
# for every protocol-P run (Holo tool calling: qwen3_coder tool parser, qwen3 reasoning parser, <= 5 images 1920x1080).
#   ADAPTER=/path/to/tuk-cua-4B bash configs/serve_vllm.sh                 # served as "tuk-cua-4B" on :8000
#   BASE=Hcompany/Holo-3.1-9B ADAPTER=/path/to/tuk-cua-9B NAME=tuk-cua-9B bash configs/serve_vllm.sh
set -euo pipefail
BASE=${BASE:-Hcompany/Holo-3.1-4B}
ADAPTER=${ADAPTER:?set ADAPTER to the adapter dir (e.g. a local snapshot of the HF repo)}
NAME=${NAME:-tuk-cua-4B}
exec vllm serve "$BASE" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --max-model-len "${MAX_LEN:-65536}" --max-num-seqs "${MAX_SEQS:-16}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --enable-prefix-caching \
  --chat-template-content-format openai \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image": {"count": 5, "width": 1920, "height": 1080}, "video": 0}' \
  --enable-lora --max-lora-rank 64 --lora-modules "$NAME=$ADAPTER" \
  ${EXTRA:-}
