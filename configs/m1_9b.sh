#!/usr/bin/env bash
# tuk-cua-9B: exactly the M1 recipe on Holo-3.1-9B; the only change is that memory forced QLoRA
# (NF4 base for the LM linears, double quant, bf16 compute; vision tower stays bf16). Same data, same hyperparameters.
#   DATA=/path/to/mix/full.jsonl OUT=/path/to/out/tuk-cua-9B bash configs/m1_9b.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL=Hcompany/Holo-3.1-9B OUT=${OUT:-$HERE/../runs/tuk-cua-9B} EXTRA_ARGS="--load-4bit ${EXTRA_ARGS:-}" \
  exec bash "$HERE/m1_4b.sh"
