#!/bin/bash
# gpt-oss-120b: CORE run or bare baseline passes, with the runner flags of the paper's runs.
# Each task's flags are set in its own block below.
#
# Usage: examples/gpt_oss_120b.sh TASK MODE SEED
#   TASK  mathgap | matchstick | countdown | chess960 | enigmata | mathconstruct | crosspl
#   MODE  core             1k-rollout CORE run (bare baseline passes over the training split, then
#                          training until 1,000 rollouts)
#         baseline-passes  ten bare passes over the training split; training is cut to one
#                          episode
#   SEED  runner seed
# Environment:
#   L2W_BASE_URLS  comma-separated OpenAI-compatible base URLs
#   L2W_MODEL      model name the servers answer to. It must contain "gpt-oss-120b": for such names
#                  the client sends reasoning effort high.
#   L2W_DRY_RUN=1  print the command instead of running it
set -euo pipefail
TASK=${1:?TASK}
MODE=${2:?MODE: core|baseline-passes}
SEED=${3:?SEED}
: "${L2W_BASE_URLS:?set L2W_BASE_URLS}"
: "${L2W_MODEL:?set L2W_MODEL}"
case "$L2W_MODEL" in
*gpt-oss-120b*) ;;
*)
  echo "L2W_MODEL must contain 'gpt-oss-120b' (see header)" >&2
  exit 2
  ;;
esac
cd "$(dirname "$0")/.."

# Shared by all tasks.
COMMON=(--model sglang --sglang-model "$L2W_MODEL"
  --snapshot-period 50 --save-period 50
  --run-baseline-train True
  --use-batching-in-baseline-train True --baseline-refill-across-passes True
  --pipeline-eval-mode concurrent
  --overlap-initial-eval True
  --use-batching-in-eval True
  --eval-refill-across-runs True
  --generation-refill True --embed-workers 8 --grade-concurrency 16
  --sglang-route-by-prompt True --embed-max-tokens 2048 --disable-streaming True
  --solve-tokens 32768 --eval-tokens 32768 --reflection-tokens 32768
  --temperature 1.0 --solve-temperature 1.0 --reflection-temperature 1.0 --eval-temperature 1.0
  --solve-top-p 1.0 --eval-top-p 1.0 --reflection-top-p 1.0
  --seed "$SEED" --llm-seed "$SEED" --run-tag "gptoss_${TASK}_${MODE}_s${SEED}")
# Bank flags of MathGAP, Matchstick, Countdown and Enigmata.
BANK_FLAGS=(--K-train 25 --K-eval 25 --min-usages 25
  --lesson-duplication-threshold 0.95 --lesson-admission-trials 1
  --ucb-beta 0.025
  --num-lessons-per-reflection 3
  --enable-biased-problem-sampling True --biased-problem-sampling-uniform-mix 0.5)
BASELINE_ONLY=(--max-rollouts 1 --run-initial-eval False --num-baseline-train-runs 10 --val-runs 1)
ENV=(SGLANG_STREAM_INCLUDE_USAGE=1 CORE_EMBEDDING_DEVICE=cpu)

case "$TASK" in
mathgap)
  FLAGS=(--task mathgap --num-train-items 100 --num-eval-items 100 --max-rollouts 1000
    --eval-period 100 --run-initial-eval True --num-baseline-train-runs 10
    --num-baseline-train-batch-calls 32 --num-train-batch-calls 24 --num-eval-batch-calls 8
    --val-runs 1 --embed-process-pool 8
    "${BANK_FLAGS[@]}" --knn-max-z 100)
  ENV+=(OMP_NUM_THREADS=8 MKL_NUM_THREADS=8)
  EXTRA=("${BASELINE_ONLY[@]}")
  ;;
matchstick)
  FLAGS=(--task matchstick --matchstick-mode default --num-train-items 100 --num-eval-items 100
    --max-rollouts 1000
    --eval-period 250 --run-initial-eval True --num-baseline-train-runs 10
    --num-baseline-train-batch-calls 64 --num-train-batch-calls 32 --num-eval-batch-calls 32
    --val-runs 1
    "${BANK_FLAGS[@]}" --knn-max-z 100)
  ENV+=(OMP_NUM_THREADS=8 MKL_NUM_THREADS=8)
  # baseline-passes: one episode, eight held-out evaluation passes.
  EXTRA=(--max-rollouts 1 --val-runs 8)
  ;;
countdown)
  FLAGS=(--task countdown --countdown-mode v1-n6mul --num-train-items 100 --num-eval-items 100
    --max-rollouts 1000
    --eval-period 250 --run-initial-eval True --num-baseline-train-runs 10
    --num-baseline-train-batch-calls 64 --num-train-batch-calls 32 --num-eval-batch-calls 32
    --val-runs 4
    "${BANK_FLAGS[@]}" --knn-max-z 100
    --embedding-provider auto --embedding-model jinaai/jina-embeddings-v2-base-en
    --embedding-device cpu)
  ENV+=(SGLANG_REASONING_EFFORT=high)
  if [ "$MODE" = baseline-passes ]; then
    # baseline-passes: 10 held-out items, no bank flags, no initial evaluation.
    FLAGS=(--task countdown --countdown-mode v1-n6mul --num-train-items 100 --num-eval-items 10
      --max-rollouts 2000
      --eval-period 250 --run-initial-eval False --num-baseline-train-runs 10
      --num-baseline-train-batch-calls 64 --num-train-batch-calls 32 --num-eval-batch-calls 32
      --val-runs 1)
  fi
  EXTRA=(--max-rollouts 1 --run-initial-eval False)
  ;;
enigmata)
  FLAGS=(--task enigmata --enigmata-task big_bench_symbolic
    --enigmata-train-file train.jsonl --enigmata-eval-file eval.jsonl
    --num-train-items 100 --num-eval-items 100 --max-rollouts 1000
    --eval-period 250 --run-initial-eval True --num-baseline-train-runs 10
    --num-baseline-train-batch-calls 64 --num-train-batch-calls 32 --num-eval-batch-calls 32
    --val-runs 1
    "${BANK_FLAGS[@]}" --knn-max-z 100)
  EXTRA=("${BASELINE_ONLY[@]}")
  ;;
chess960)
  # Eight baseline passes in the CORE run (ten in the baseline-passes run).
  FLAGS=(--task chess960 --num-train-items 100 --knn-max-z 100 --num-eval-items 100 --max-rollouts
    1000
    --eval-period 250 --run-initial-eval True --num-baseline-train-runs 8
    --num-baseline-train-batch-calls 64 --num-train-batch-calls 32 --num-eval-batch-calls 32
    --val-runs 4 --embed-process-pool 8)
  ENV+=(SGLANG_REASONING_EFFORT=high)
  EXTRA=("${BASELINE_ONLY[@]}")
  ;;
mathconstruct)
  FLAGS=(--task mathconstruct --num-train-items 60 --num-eval-items 60 --max-rollouts 1000
    --eval-period 250 --run-initial-eval True --num-baseline-train-runs 10
    --num-baseline-train-batch-calls 64 --num-train-batch-calls 32 --num-eval-batch-calls 32
    --val-runs 4 --embed-process-pool 8
    --knn-max-z 60)
  ENV+=(SGLANG_REASONING_EFFORT=high)
  EXTRA=("${BASELINE_ONLY[@]}")
  ;;
crosspl)
  FLAGS=(--task crosspl --num-train-items 99 --num-eval-items 100 --crosspl-timeout-s 60
    --knn-max-z 99
    --max-rollouts 1000
    --eval-period 250 --run-initial-eval True --num-baseline-train-runs 10
    --num-baseline-train-batch-calls 64 --num-train-batch-calls 32 --num-eval-batch-calls 32
    --val-runs 4 --embed-process-pool 8)
  ENV+=(SGLANG_REASONING_EFFORT=high OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
    TOKENIZERS_PARALLELISM=false)
  EXTRA=("${BASELINE_ONLY[@]}")
  ;;
*)
  echo "unknown TASK: $TASK" >&2
  exit 2
  ;;
esac

RUNNER_FLAGS=("${FLAGS[@]}" "${COMMON[@]}")
case "$MODE" in
core) ;;
baseline-passes) RUNNER_FLAGS+=("${EXTRA[@]}") ;;
*)
  echo "unknown MODE: $MODE" >&2
  exit 2
  ;;
esac

CMD=(env "${ENV[@]}" "${PYTHON:-python}" run_core.py "${RUNNER_FLAGS[@]}" --sglang-base-url
  "$L2W_BASE_URLS")
if [ "${L2W_DRY_RUN:-0}" = 1 ]; then
  printf '%q ' "${CMD[@]}"
  echo
  exit 0
fi
exec "${CMD[@]}"
