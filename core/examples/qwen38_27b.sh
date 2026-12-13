#!/bin/bash
# Qwen3.8-27B: CORE run, bare evaluation, or in-context evaluation of a frozen bank, with the runner
# flags of the paper's runs.
#
# Usage: examples/qwen38_27b.sh TASK MODE SEED [BANK_RUN_DIR]
#   TASK  mathgap | matchstick | countdown | chess960 | enigmata | mathconstruct | crosspl
#   MODE  core       1k-rollout CORE run: ten bare baseline passes over the training split, an
#                    initial held-out evaluation, then training until 1,000 rollouts (held-out
#                    evaluation every 250)
#         bare       bare evaluation: ten passes over the held-out split without insights (eight for
#                    Matchstick), preceded by ten bare baseline passes over the training split
#         incontext  in-context evaluation of a frozen bank: eight passes over the held-out split
#                    with the bank of BANK_RUN_DIR (the run directory of a finished CORE run) in the
#                    prompt; no training
#   SEED  runner seed
# Environment:
#   L2W_BASE_URLS  comma-separated OpenAI-compatible base URLs, for example
#                  http://127.0.0.1:30000/v1,http://127.0.0.1:30001/v1
#   L2W_MODEL      model name the servers answer to
#   L2W_DRY_RUN=1  print the command instead of running it
set -euo pipefail
TASK=${1:?TASK}
MODE=${2:?MODE: core|bare|incontext}
SEED=${3:?SEED}
BANK=${4:-}
: "${L2W_BASE_URLS:?set L2W_BASE_URLS}"
: "${L2W_MODEL:?set L2W_MODEL}"
cd "$(dirname "$0")/.."

NTRAIN=100
NEVAL=100
KNNZ=100
BARE_VAL_RUNS=10
case "$TASK" in
mathgap) TASK_FLAGS=(--task mathgap) ;;
matchstick)
  TASK_FLAGS=(--task matchstick --matchstick-mode default)
  BARE_VAL_RUNS=8
  ;;
countdown) TASK_FLAGS=(--task countdown --countdown-mode v1-n6mul) ;;
chess960) TASK_FLAGS=(--task chess960) ;;
enigmata) TASK_FLAGS=(--task enigmata --enigmata-task big_bench_symbolic
  --enigmata-train-file train.jsonl --enigmata-eval-file eval.jsonl) ;;
mathconstruct)
  TASK_FLAGS=(--task mathconstruct)
  NTRAIN=60
  NEVAL=60
  KNNZ=60
  ;;
crosspl)
  TASK_FLAGS=(--task crosspl)
  NTRAIN=99
  KNNZ=99
  ;;
*)
  echo "unknown TASK: $TASK" >&2
  exit 2
  ;;
esac

RUNNER_FLAGS=("${TASK_FLAGS[@]}"
  --num-train-items "$NTRAIN" --num-eval-items "$NEVAL"
  --model sglang --sglang-model "$L2W_MODEL"
  --max-rollouts 1000
  --eval-period 250 --snapshot-period 50 --save-period 50
  --run-initial-eval True --run-baseline-train True --num-baseline-train-runs 10
  --use-batching-in-baseline-train True --num-baseline-train-batch-calls 64
  --baseline-refill-across-passes True
  --pipeline-eval-mode concurrent
  --overlap-initial-eval True
  --num-train-batch-calls 32
  --use-batching-in-eval True --num-eval-batch-calls 32
  --eval-refill-across-runs True --val-runs 4
  --generation-refill True --embed-workers 8 --grade-concurrency 16
  --sglang-route-by-prompt True --embed-max-tokens 2048 --disable-streaming True
  --solve-tokens 32768 --eval-tokens 32768 --reflection-tokens 32768
  --temperature 1.0 --solve-temperature 1.0 --reflection-temperature 1.0 --eval-temperature 1.0
  --solve-top-p 0.95 --eval-top-p 0.95 --reflection-top-p 0.95
  --K-train 25 --K-eval 25 --min-usages 25
  --lesson-duplication-threshold 0.95 --lesson-admission-trials 1
  --knn-max-z "$KNNZ" --ucb-beta 0.025
  --num-lessons-per-reflection 3
  --enable-biased-problem-sampling True --biased-problem-sampling-uniform-mix 0.5
  --reflection-reasoning-effort medium
  --seed "$SEED" --llm-seed "$SEED" --run-tag "qwen_${TASK}_${MODE}_s${SEED}")

case "$MODE" in
core) ;;
bare) RUNNER_FLAGS+=(--max-rollouts 1 --val-runs "$BARE_VAL_RUNS") ;;
incontext)
  : "${BANK:?BANK_RUN_DIR (run directory of a finished CORE run) is required for MODE=incontext}"
  RUNNER_FLAGS+=(--eval-only True --load-from-past-run "$BANK"
    --run-baseline-train False --run-initial-eval False
    --max-rollouts 1 --val-runs 8)
  ;;
*)
  echo "unknown MODE: $MODE" >&2
  exit 2
  ;;
esac

CMD=(env SGLANG_CHAT_TEMPLATE_REASONING_EFFORT=low SGLANG_DEFAULT_TOP_K=20
  CORE_EMBEDDING_DEVICE=cpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
  "${PYTHON:-python}" run_core.py "${RUNNER_FLAGS[@]}" --sglang-base-url "$L2W_BASE_URLS")
if [ "${L2W_DRY_RUN:-0}" = 1 ]; then
  printf '%q ' "${CMD[@]}"
  echo
  exit 0
fi
exec "${CMD[@]}"
