#!/bin/bash
# Pool building: harvested rollouts -> accepted training rows (bare problem prompt -> the solution
# written with insights). CPU only, no model is called. Run from distill/.
set -euo pipefail

MODEL=${MODEL:?qwen27b | oss120b}
TASK=${TASK:?mathgap | matchstick | countdown | chess960 | enigmata_big_bench_symbolic | mathconstruct | crosspl}
H=${H:?harvest directory holding full.attempts.jsonl and PROVENANCE.json}
CELL=${CELL:-${MODEL}_${TASK}} # name of the pool
POOLS=${POOLS:-work/pools}

export L2W_CORE_DIR=${L2W_CORE_DIR:-../core}
# frozen split files, see ../finetune/README.md
export L2W_FROZEN_DATA_DIR=${L2W_FROZEN_DATA_DIR:-../finetune/data/frozen}
# tokenizers: Hugging Face ids by default; set L2W_OSS_TOKENIZER / L2W_QWEN_TOKENIZER to local
# directories when offline
# CrossPL only: the regrade runs each candidate program. Set CROSSPL_GRADER_PYTHON to a Python
# 3.10 with numpy (required), and CROSSPL_DATA_DIR / CROSSPL_GSL_PREFIX if ../crosspl_env is not
# set up in place.

python build_pool.py --adhoc "$CELL" --adhoc-task "$TASK" --adhoc-model "$MODEL" \
  --adhoc-guided-dir "$H" --out "$POOLS"

# Training rows:
#   $POOLS/$CELL/guided/train_oss_hf.jsonl   gpt-oss-120b, local trainer
#                                                   (../finetune/hf_lora_train.py)
#   $POOLS/$CELL/guided/train_tinker.jsonl   gpt-oss-120b, Tinker trainer
#                                                   (../finetune/tinker_sft.py)
#   $POOLS/$CELL/guided/train_qwen.jsonl     Qwen3.8-27B (../finetune/qwen/)
# $POOLS/$CELL/MANIFEST.json has the accepted count and every rejection reason.
ls -l "$POOLS/$CELL/guided"
