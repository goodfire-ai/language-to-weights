#!/bin/bash
# Harvest for Qwen3.8-27B: 16 rollouts on each training problem with the bank's insights in the
# prompt. Plain commands with the settings used for the paper; run from distill/. One server (two
# GPUs), one client.
set -euo pipefail

# mathgap | matchstick | countdown | chess960 | enigmata | mathconstruct | crosspl
TASK=${TASK:-mathgap}
SEED=${SEED:-1} # 1 | 2 | 3: each seed harvests from its own CORE run
SRC_RUN=${SRC_RUN:?finished CORE run directory of this task, model and seed (holds checkpoint.json and config.json)}
QWEN_FP8=${QWEN_FP8:?Qwen3.8-27B FP8 weights, the model the CORE run was served with}
H=${H:-work/harvest/qwen27b_${TASK}_seed${SEED}}
mkdir -p "$H"
PORT=${PORT:-30400}
export L2W_CORE_DIR=${L2W_CORE_DIR:-../core}
# the insight embedder of the client runs on CPU, as in the paper's harvests
export CORE_EMBEDDING_DEVICE=cpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

case "$SEED" in 1) SEED_OFFSET=0 ;; 2) SEED_OFFSET=1600 ;; 3) SEED_OFFSET=3200 ;; esac
# RETR: retrieval flags. MathConstruct passes none: the client then takes K and the minimum
# number of uses from the CORE run's config (25 and 25 in the paper's runs).
RETR=(--min-usages 25 --target-k 25)
TASK_FLAGS=()
# CrossPL (case study) needs the task files and the GSL build of ../crosspl_env
# (scripts/setup_all.sh there); the client grades by running each candidate program, so its
# interpreter needs numpy.
case "$TASK" in
matchstick) TASK_FLAGS=(--matchstick-mode default) ;;
mathconstruct) RETR=() ;;
esac

python -m sglang.launch_server --model "$QWEN_FP8" --reasoning-parser qwen3 \
  --context-length 262144 --cuda-graph-max-bs 64 --speculative-algorithm NEXTN \
  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --host 127.0.0.1 --port $PORT --tp 2 --mem-fraction-static 0.85 >"$H/serve.log" 2>&1 &
SERVER=$!
until grep -q 'ready to roll' "$H/serve.log"; do sleep 10; done

# top-k 20 and low reasoning effort are sent by the client, which reads them from the two
# environment variables
SGLANG_DEFAULT_TOP_K=20 SGLANG_CHAT_TEMPLATE_REASONING_EFFORT=low python harvest.py \
  --task "$TASK" --model-family qwen --base-url http://127.0.0.1:$PORT/v1 --model "$QWEN_FP8" \
  --source-run "$SRC_RUN" "${TASK_FLAGS[@]}" --max-tokens 32768 --temperature 1.0 \
  --top-p 0.95 "${RETR[@]}" --seed-offset $SEED_OFFSET --n-samples 16 --concurrency 32 \
  --out "$H/full" >"$H/full.log" 2>&1
kill $SERVER

# $H/full.attempts.jsonl now holds 16 rollouts per training problem; next: 3_build_pool.sh
wc -l "$H/full.attempts.jsonl"
