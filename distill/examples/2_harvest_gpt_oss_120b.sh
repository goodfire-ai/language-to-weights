#!/bin/bash
# Harvest for gpt-oss-120b: 16 rollouts on each training problem with the bank's insights in the
# prompt. Plain commands with the settings used for the paper; run from distill/. One server (four
# GPUs), one client.
set -euo pipefail

# mathgap | matchstick | countdown | chess960 | enigmata | mathconstruct | crosspl
TASK=${TASK:-mathgap}
SEED=${SEED:-1} # 1 | 2 | 3: each seed harvests from its own CORE run
SRC_RUN=${SRC_RUN:?finished CORE run directory of this task, model and seed (holds checkpoint.json and config.json)}
OSS_RELEASED=${OSS_RELEASED:?openai/gpt-oss-120b as released, local directory}
H=${H:-work/harvest/oss120b_${TASK}_seed${SEED}}
mkdir -p "$H"
PORT=${PORT:-30400}
export L2W_CORE_DIR=${L2W_CORE_DIR:-../core}
# the insight embedder of the client runs on CPU, as in the paper's harvests
export CORE_EMBEDDING_DEVICE=cpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Token cap: 32768 for seed 1; 29000 for seeds 2 and 3, except Enigmata and MathConstruct (32768
# on every seed).
if [ "$SEED" = 1 ] || [ "$TASK" = enigmata ] || [ "$TASK" = mathconstruct ]; then
  MAXTOK=32768
else
  MAXTOK=29000
fi
# RETR: retrieval flags. Enigmata and MathConstruct pass none: the client then takes K and the
# minimum number of uses from the CORE run's config (25 and 25 in the paper's runs).
RETR=(--min-usages 25 --target-k 25)
TASK_FLAGS=()
# CrossPL needs the task files and the GSL build of ../crosspl_env; the client's interpreter needs
# numpy.
case "$TASK" in
matchstick) TASK_FLAGS=(--matchstick-mode default) ;;
mathconstruct) RETR=() ;;
# Enigmata: train.jsonl / eval.jsonl are the split file names of the task, the same ones the CORE
# run was started with
enigmata)
  RETR=()
  TASK_FLAGS=(--enigmata-task big_bench_symbolic --train-file train.jsonl --eval-file eval.jsonl)
  ;;
esac

python -m sglang.launch_server --model "$OSS_RELEASED" --reasoning-parser gpt-oss --host 127.0.0.1 \
  --port $PORT --tp 4 --ep-size 4 --mem-fraction-static 0.85 --context-length 131072 \
  --cuda-graph-max-bs 32 >"$H/serve.log" 2>&1 &
SERVER=$!
until grep -q 'ready to roll' "$H/serve.log"; do sleep 10; done

# no top-k is sent; the client sends reasoning effort high with every request
SGLANG_REASONING_EFFORT=high python harvest.py \
  --task "$TASK" --model-family gpt-oss --base-url http://127.0.0.1:$PORT/v1 \
  --model "$OSS_RELEASED" --source-run "$SRC_RUN" "${TASK_FLAGS[@]}" --max-tokens $MAXTOK \
  --temperature 1.0 --top-p 1.0 "${RETR[@]}" --n-samples 16 --concurrency 32 --out "$H/full" \
  >"$H/full.log" 2>&1
kill $SERVER

# $H/full.attempts.jsonl now holds 16 rollouts per training problem; next: 3_build_pool.sh
wc -l "$H/full.attempts.jsonl"
