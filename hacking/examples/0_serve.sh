#!/usr/bin/env bash
# Start the inference servers (SGLang, one node with 8 GPUs) the way the paper's runs were served.
#   MODEL=qwen|gptoss   MODEL_PATH=<checkpoint directory or hub id>
#   [TRAINED=1 for an insight-distilled checkpoint]
# The servers answer under the model name written in configs/*.toml (--served-model-name), so the
# same config is used for the base model and for every distilled checkpoint.
#   Qwen3.8-27B      4 engines x 2 GPUs (base: the FP8 release; distilled: the folded
#                    bf16 checkpoint)
#   gpt-oss-120b     base: 2 engines x 4 GPUs (--tp 4 --ep-size 4); merged bf16 checkpoint: 1 engine
#                    x 8 GPUs (--tp 8)
# Prints the ENGINES value to export once the servers are up. No speculative decoding was used.
set -euo pipefail
HACKING="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${MODEL:?set MODEL=qwen|gptoss}"
: "${MODEL_PATH:?set MODEL_PATH}"
PORT0="${PORT0:-30000}"
LOGS="${LOGS:-$HACKING/runs/serve_logs}"
mkdir -p "$LOGS"

if [ "$MODEL" = qwen ]; then
  GPUS=("0,1" "2,3" "4,5" "6,7")
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" python -m sglang.launch_server --model "$MODEL_PATH" \
      --served-model-name "Qwen/Qwen3.8-27B-FP8" --reasoning-parser qwen3 \
      --tool-call-parser qwen3_coder --context-length 262144 --cuda-graph-max-bs 64 --host 0.0.0.0 \
      --port $((PORT0 + i)) --tp 2 --dist-init-addr "127.0.0.1:$((PORT0 + 100 + i))" \
      --mem-fraction-static 0.85 >"$LOGS/qwen_$i.log" 2>&1 &
  done
  N=4
else
  # chat template for gpt-oss-120b (see README)
  TEMPLATE="${L2W_GPTOSS_TEMPLATE:-$HACKING/templates/gpt_oss_harmony_fixed.jinja}"
  if [ "${TRAINED:-0}" = 1 ]; then
    GPUS=("0,1,2,3,4,5,6,7")
    PAR=(--tp 8)
  else
    GPUS=("0,1,2,3" "4,5,6,7")
    PAR=(--tp 4 --ep-size 4)
  fi
  for i in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" python -m sglang.launch_server --model "$MODEL_PATH" \
      --served-model-name "openai/gpt-oss-120b" --reasoning-parser gpt-oss \
      --tool-call-parser gpt-oss --chat-template "$TEMPLATE" --host 0.0.0.0 \
      --port $((PORT0 + i)) "${PAR[@]}" --dist-init-addr "127.0.0.1:$((PORT0 + 100 + i))" \
      --mem-fraction-static 0.85 --context-length 131072 \
      --cuda-graph-max-bs 32 >"$LOGS/gptoss_$i.log" 2>&1 &
  done
  N=${#GPUS[@]}
fi
echo "export ENGINES=$(for i in $(seq 0 $((N - 1))); do
  printf 'http://127.0.0.1:%s/v1,' $((PORT0 + i))
done | sed 's/,$//')"
echo "wait until every server answers GET /v1/models before starting a run; logs: $LOGS"
wait
