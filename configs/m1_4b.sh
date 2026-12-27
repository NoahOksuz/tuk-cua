#!/usr/bin/env bash
# tuk-cua-4B (M1) training recipe, as used for the released adapter.
# Holo-3.1-4B, LoRA r64 / alpha 128 on the language model's linear layers (vision tower frozen), lr 5e-5 cosine
# to 0.1x with 10 warmup optimizer steps, micro-batch 1 x grad-accum 8, adamw8bit, bf16, gradient checkpointing,
# per-token weights action 1.0 / reasoning 0.4 (norm "tokens"), per-sample weights from the mix
# (teacher 1.0 / student 0.5), 1.5 epochs (~2,400 optimizer steps on 13,000 samples), shuffle seed 0.
# One RTX 5090: ~16 h, ~17 GB peak.
#
#   DATA=/path/to/mix/full.jsonl OUT=/path/to/out/tuk-cua-4B bash configs/m1_4b.sh
#   MODE=memtest DATA=/path/to/pack/longest.jsonl bash configs/m1_4b.sh     # 24 steps on the longest samples
#   RESUME=$OUT/ckpt-00XXXX ... bash configs/m1_4b.sh                       # resume after a crash (same data/args)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-python}
MODEL=${MODEL:-Hcompany/Holo-3.1-4B}
DATA=${DATA:?set DATA to the SFT mix (.jsonl, see train/scripts/sft_v1_mix.py)}
OUT=${OUT:-$HERE/runs/tuk-cua-4B}
EPOCHS=${EPOCHS:-1.5}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
RECIPE=(--model "$MODEL" --mode lora --lora-r 64 --shuffle 0 --grad-accum 8 --schedule cosine --warmup 10
  --lr 5e-5 --reasoning-weight 0.4 --weight-norm tokens --optim adamw8bit --guard-nonfinite --log-opt-steps
  ${EXTRA_ARGS:-})
[ -n "${WANDB_PROJECT:-}" ] && RECIPE+=(--wandb-project "$WANDB_PROJECT" --wandb-run "$(basename "$OUT")")
cd "$HERE/train"
if [ "${MODE:-full}" = memtest ]; then
  exec $PY scripts/sft.py "${RECIPE[@]}" --data "$DATA" --steps 24 --log-every 1 --out "$OUT.memtest.json"
fi
EXTRA=(); [ -n "${RESUME:-}" ] && EXTRA=(--resume "$RESUME")
exec $PY scripts/sft.py "${RECIPE[@]}" --data "$DATA" --epochs "$EPOCHS" --log-every 8 --save-every 100 \
  --keep-ckpts 3 --save "$OUT" --out "$OUT.json" "${EXTRA[@]}"
