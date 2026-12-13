#!/bin/bash
# gpt-oss-120b LoRA fit on local GPUs with Hugging Face transformers + PEFT, then merge into
# full-precision weights. This is the trainer of the skill-editing results and of the
# learning-rate selection. One node with eight GPUs. Plain command with the settings used for the
# paper; run from finetune/.
set -euo pipefail

ROWS=${ROWS:?train_oss_hf.jsonl of the pool (../distill/build_pool.py)}
OSS_HF=${OSS_HF:?openai/gpt-oss-120b checkpoint directory, as released}
OUT=${OUT:-work/lora/$(basename "$(dirname "$(dirname "$ROWS")")")}
# when this model is served for the CORE runner, set SGLANG_REASONING_EFFORT=high for the runner
MERGED=${MERGED:-${OUT}_merged}
mkdir -p "$(dirname "$OUT")"
SFT_SEED=${SFT_SEED:-1234}

# LORA_ALPHA=32 is the skill-editing setting. Without it the trainer uses 2 x rank = 64.
HF_DIR=$OSS_HF TRAIN_JSONL=$ROWS OUT_DIR=$OUT MERGE_OUT=$MERGED LORA_TARGETS=broad LORA_RANK=32 \
  LORA_ALPHA=32 LR=3e-5 MAX_STEPS=200 GRAD_ACC=16 BATCH=1 SEED=$SFT_SEED SAVE_EVERY=50 \
  MAXLEN=28000 ATTN_IMPL=flash_attention_3 GPU_CAP_GIB=36 CHUNKED_CE=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python hf_lora_train.py 2>&1 | tee \
  -a "$OUT.train.log"

# $OUT/adapter_final/  the adapter;  $OUT/run_manifest.json  settings and trained tensors;
# $MERGED/  standalone model
[ -s "$OUT/adapter_final/adapter_model.safetensors" ]
[ -s "$MERGED/config.json" ]
