#!/usr/bin/env bash
# Serve merged tuk-cua-4B (or a base + LoRA adapter like tuk-cua-9B) through vLLM's OpenAI-compatible API,
# with the Holo tool-calling flags used for every protocol-P run (qwen3_coder tool parser, qwen3 reasoning parser,
# <= 5 images 1920x1080).
#   bash configs/serve_vllm.sh                                            # merged noahoksuz/tuk-cua-4B on :8000
#   MODEL=/path/to/tuk-cua-4B-merged NAME=tuk-cua-4B bash configs/serve_vllm.sh
#   BASE=Hcompany/Holo-3.1-9B ADAPTER=/path/to/tuk-cua-9B NAME=tuk-cua-9B bash configs/serve_vllm.sh
set -euo pipefail
NAME=${NAME:-tuk-cua-4B}
LORA_ARGS=()
if [ -n "${ADAPTER:-}" ]; then
  TARGET=${BASE:-Hcompany/Holo-3.1-4B}
  LORA_ARGS=(--enable-lora --max-lora-rank "${MAX_LORA_RANK:-64}" --lora-modules "$NAME=$ADAPTER")
else
  TARGET=${MODEL:-noahoksuz/tuk-cua-4B}
  LORA_ARGS=(--served-model-name "$NAME")
fi
exec vllm serve "$TARGET" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --max-model-len "${MAX_LEN:-32768}" --max-num-seqs "${MAX_SEQS:-16}" \
  --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --enable-prefix-caching \
  --chat-template-content-format openai \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image": {"count": 5, "width": 1920, "height": 1080}, "video": 0}' \
  "${LORA_ARGS[@]}" \
  ${EXTRA:-}
