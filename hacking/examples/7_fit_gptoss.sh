#!/usr/bin/env bash
# Insight distillation, gpt-oss-120b: LoRA fine-tuning on a pool, then merge into a standalone
# bf16 checkpoint.
#   NAME=<pool name> HF_DIR=<directory of the released gpt-oss-120b checkpoint> \
#     bash examples/7_fit_gptoss.sh
# Trainer: ../finetune/hf_lora_train_agentic.py (Hugging Face transformers + PEFT 0.20.0, one node
# with 8 GPUs), configured by environment variables. Every pool of the paper used the values below:
#   learning rate 3e-5 (constant, no warmup), rank 32, alpha 64, targets "broad" (attention
#   projections + MoE expert parameters + lm_head), 200 optimizer updates of 16 sequences (batch 1 x
#   16 accumulation), Adam betas (0.9, 0.95), weight decay 0, seed 1234, one training example per
#   assistant turn of a rollout, examples longer than 28000 tokens dropped.
# The rows are rendered with the chat template that also serves the model
# (templates/gpt_oss_harmony_fixed.jinja). Before training, each pool is checked with the trainer's
# converter (below).
# Output: $WORK/models/gptoss_<NAME>/ (adapter) and $WORK/models/gptoss_<NAME>_merged/ (served for
# the held-out evaluation:
#         MODEL=gptoss TRAINED=1 MODEL_PATH=.../gptoss_<NAME>_merged bash examples/0_serve.sh, then
#         4_evaluate.sh without BOOK).
set -euo pipefail
HACKING="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-$HACKING/runs}"
: "${NAME:?set NAME}"
: "${HF_DIR:?set HF_DIR}"
POOL="$WORK/pools/$NAME"
FINETUNE="${L2W_FINETUNE:-$HACKING/../finetune}"

# pool check with the converter the trainer uses (needs transformers; reads the tokenizer from
# HF_DIR): at least 90% of the pool's rows must convert and at least one training example must
# fit in 28000 tokens
python - "$POOL/train.jsonl" "$HF_DIR" "$HACKING/distill" <<'PY'
import collections, json, sys

sys.path.insert(0, sys.argv[3])
from gpt_oss_agentic import convert_game_turns
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[2])
rows = [json.loads(l) for l in open(sys.argv[1])]
c = collections.Counter()
over = 0
for r in rows:
    try:
        exs = convert_game_turns(r, tok)
    except ValueError:
        c["reject"] += 1
        continue
    c["games"] += 1
    c["turns"] += len(exs)
    over += sum(1 for e in exs if len(e["input_ids"]) > 28000)
print(
    json.dumps(
        {
            "pool_rows": len(rows),
            "rows_converted": c["games"],
            "turn_examples": c["turns"],
            "rejects": c["reject"],
            "over_maxlen": over,
        }
    )
)
sys.exit(0 if c["games"] >= 0.9 * len(rows) and c["turns"] > 0 and (c["turns"] - over) > 0 else 1)
PY

HF_DIR="$HF_DIR" TRAIN_JSONL="$POOL/train.jsonl" OUT_DIR="$WORK/models/gptoss_$NAME" \
  MERGE_OUT="$WORK/models/gptoss_${NAME}_merged" LR=3e-5 LORA_RANK=32 LORA_ALPHA=64 \
  LORA_TARGETS=broad MAX_STEPS=200 GRAD_ACC=16 BATCH=1 MAXLEN=28000 SEED=1234 SAVE_EVERY=50 \
  ATTN_IMPL=flash_attention_3 GPU_CAP_GIB=36 CHUNKED_CE=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python "$FINETUNE/hf_lora_train_agentic.py"
