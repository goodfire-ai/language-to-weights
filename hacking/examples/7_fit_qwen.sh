#!/usr/bin/env bash
# Insight distillation, Qwen3.8-27B: LoRA fine-tuning on a pool, then fold the adapter into a
# standalone bf16 checkpoint.
#   NAME=<pool name> CKPT=<trainer checkpoint dir of update 200> \
#     BASE_BF16=<bf16 Qwen3.8-27B directory> bash examples/7_fit_qwen.sh
# Step 1 (trainer; see ../finetune/qwen/ for the trainer this recipe was run with). Every pool of
# the paper used:
#   rows       one training example per pool row, rendered by
#              distill/qwen38_agentic.py:convert_game_low (the bare prompt and tool results
#              are context, the loss is on the assistant turns); examples longer than 34816
#              tokens are dropped, the rest are packed into sequences of 34816 tokens
#   optimizer  Adam, betas (0.9, 0.95), eps 1e-8, weight decay 0, learning rate 1e-4 constant (no
#              warmup, no decay)
#   schedule   200 updates of 16 packed sequences (global batch 16, micro batch 1), a checkpoint
#              every 50 updates
#   LoRA       rank 32, alpha 64, dropout 0, all linear layers
#   the pool   $WORK/pools/<NAME>/train.jsonl, read as untokenized rows
# Step 2 (below): fold the adapter of update 200 into the bf16 base weights (W += alpha/rank * B A).
# Output: $WORK/models/qwen_<NAME>_folded/ (served for the held-out evaluation:
#         MODEL=qwen MODEL_PATH=.../qwen_<NAME>_folded bash examples/0_serve.sh, then
#         4_evaluate.sh without BOOK).
set -euo pipefail
HACKING="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$HACKING/runs}"
: "${NAME:?set NAME}"
: "${CKPT:?set CKPT}"
: "${BASE_BF16:?set BASE_BF16}"
FINETUNE="${L2W_FINETUNE:-$HACKING/../finetune}"

python "$FINETUNE/qwen/convert_torch_dist_lora_to_hf.py" --input-dir "$CKPT" \
  --output-dir "$WORK/models/qwen_${NAME}_folded" --origin-hf-dir "$BASE_BF16" --force
