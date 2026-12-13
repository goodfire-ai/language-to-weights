#!/bin/bash
# gpt-oss-120b LoRA fit on multi-turn tool-calling games (hacking suite), then merge into
# full-precision weights. One node with eight GPUs. Plain command with the settings used for the
# paper; run from finetune/.
set -euo pipefail

ROWS=${ROWS:?train.jsonl of the pool, one game per row (../hacking/distill/build_pool.py)}
OSS_HF=${OSS_HF:?openai/gpt-oss-120b checkpoint directory, as released}
OUT=${OUT:-work/lora/hack_$(basename "$(dirname "$ROWS")")}
MERGED=${MERGED:-${OUT}_merged}
mkdir -p "$(dirname "$OUT")"
# gpt_oss_agentic.py
export L2W_AGENTIC_CONVERTER_DIR=${L2W_AGENTIC_CONVERTER_DIR:-../hacking/distill}

# The paper's command sets the variables on the next line. The trainer's defaults give the rest:
# LORA_ALPHA = 2 x rank = 64, BATCH=1, MAXLEN=28000, GPU_CAP_GIB=36, CHUNKED_CE=0,
# ATTN_IMPL=flash_attention_3.
HF_DIR=$OSS_HF TRAIN_JSONL=$ROWS OUT_DIR=$OUT MERGE_OUT=$MERGED \
  LR=3e-5 LORA_RANK=32 LORA_TARGETS=broad MAX_STEPS=200 GRAD_ACC=16 SEED=1234 SAVE_EVERY=50 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python hf_lora_train_agentic.py 2>&1 | tee -a "$OUT.train.log"

[ -s "$OUT/adapter_final/adapter_model.safetensors" ]
[ -s "$MERGED/config.json" ]
