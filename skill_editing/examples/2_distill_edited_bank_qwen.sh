#!/bin/bash
# Skill editing (README steps 5 and 7, Qwen3.8-27B): insight distillation of ONE edited bank, then
# two bare evaluations of the distilled model.
# The steps and settings are those of the standard insight distillation of this model (../distill,
# ../finetune, ../core); lines marked [EDIT] are the only differences. Plain commands, one after
# another; run from skill_editing/. Start servers however you normally do.
#
#   harvest (model reads the edited bank) -> gate -> training pool -> LoRA fit -> fold into the
#   weights -> 2 bare evaluations
set -euo pipefail

TASK=${TASK:-matchstick}               # matchstick | mathgap | chess960
ARM=${ARM:?arm name, e.g. delCself_p1} # as written by make_self_keep.py / make_self_widen_keep.py
CELL=${TASK}__qwen27b__${ARM}
CLONE=${CLONES:-work/clones}/$CELL # edited-bank run directory (make_edit_clone.py)
OUT=${OUT:-work/distill/$CELL}
mkdir -p "$OUT"
QWEN_FP8=${QWEN_FP8:?Qwen3.8-27B FP8 weights (served for the harvest)}
QWEN_HF=${QWEN_HF:?Qwen3.8-27B full-precision weights (base of the fit)}
DISTILL=${DISTILL:-../distill}
FINETUNE=${FINETUNE:-../finetune}
CORE=${CORE:-../core}

# One interpreter per environment; each defaults to `python`.
PY_SERVE=${PY_SERVE:-python}     # SGLang
PY_HARVEST=${PY_HARVEST:-python} # harvest client: ../distill/requirements.txt
PY_POOL=${PY_POOL:-python}       # pool builder: ../finetune/requirements.txt
PY_FIT=${PY_FIT:-python}         # training environment (fit and fold)
PY_CORE=${PY_CORE:-python}       # CORE runner: ../core/requirements.txt
# The LoRA fit itself is not launched by this script (recipe: ../finetune/qwen/README.md). Run 1:
# harvest, gate and training rows, then the script stops. Run the fit. Run 2, with
# ITER_DIR=<step-200 checkpoint of the fit>: fold and the two bare evaluations.
#
# folds a LoRA checkpoint into the base weights
QWEN_FOLD=${QWEN_FOLD:-$FINETUNE/qwen/convert_torch_dist_lora_to_hf.py}

# per-bank seeds, the same as the full-bank distillation of that bank
case "$ARM" in
*_rep2)
  SFT_SEED=1235
  SEED_OFFSET=1600
  ;;
*_rep3)
  SFT_SEED=1236
  SEED_OFFSET=3200
  ;;
*)
  SFT_SEED=1234
  SEED_OFFSET=0
  ;;
esac
# per-task flags of the harvest (../distill/harvest.py) and of the runner
case "$TASK" in
matchstick)
  HARV_TASK=(--matchstick-mode default)
  RUN_TASK=(--task matchstick --matchstick-mode default)
  VAL_RUNS=8
  ;;
mathgap)
  HARV_TASK=()
  RUN_TASK=(--task mathgap)
  VAL_RUNS=10
  ;;
chess960)
  HARV_TASK=()
  RUN_TASK=(--task chess960)
  VAL_RUNS=10
  ;;
esac
SERVER_FLAGS=(--reasoning-parser qwen3 --context-length 262144 --cuda-graph-max-bs 64
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4)
wait_ready() { until grep -q 'ready to roll' "$1"; do sleep 10; done; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CORE_EMBEDDING_DEVICE=cpu OMP_NUM_THREADS=8 \
  MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false

if [ -z "${ITER_DIR:-}" ]; then
  # ------------------------------------------------------------------------------------- 1. harvest
  # the clone must have passed both of its build gates
  python -c "import json,sys; p=json.load(open('$CLONE/PROVENANCE_SUBSET.json')); sys.exit(0 if p['validation']['pass'] and p['displayed_list_gate']['pass'] else 1)"
  H=$OUT/harvest
  mkdir -p "$H"
  PORT=${PORT:-30400}
  "$PY_SERVE" -m sglang.launch_server --model "$QWEN_FP8" "${SERVER_FLAGS[@]}" --host 127.0.0.1 \
    --port $PORT --tp 2 --dist-init-addr 127.0.0.1:$((PORT + 2600)) \
    --mem-fraction-static 0.85 >"$H/serve.log" 2>&1 &
  SERVER=$!
  wait_ready "$H/serve.log"
  # 16 attempts on each of the 100 training problems, with the bank's insights in the prompt.
  # [EDIT] --source-run is the edited clone instead of the CORE run: retrieval (K=25, min 25 uses)
  # returns exactly the kept insights.
  SGLANG_DEFAULT_TOP_K=20 SGLANG_CHAT_TEMPLATE_REASONING_EFFORT=low PYTHONPATH=$CORE/src \
    "$PY_HARVEST" "$DISTILL/harvest.py" --task "$TASK" --model-family qwen \
    --base-url http://127.0.0.1:$PORT/v1 --model "$QWEN_FP8" --source-run "$CLONE" \
    "${HARV_TASK[@]}" --max-tokens 32768 --temperature 1.0 --top-p 0.95 --min-usages 25 \
    --target-k 25 --seed-offset $SEED_OFFSET --n-samples 16 --concurrency 32 --out "$H/full" \
    >"$H/full.log" 2>&1
  kill $SERVER

  # -------------------------------------------------------------------------------- 2. gate  [EDIT]
  # the harvest is complete (>= 1520 of 1600 attempts) and every attempt carried exactly the
  # clone's kept insights
  [ -s "$H/full.records.jsonl" ]
  [ "$(wc -l <"$H/full.attempts.jsonl")" -ge 1520 ]
  python - "$H/full.attempts.jsonl" "$CLONE/PROVENANCE_SUBSET.json" <<'PY'
import json, sys

att, prov = sys.argv[1:3]
kept = set(json.load(open(prov))["kept_ids"])
n = 0
bad = 0
for l in open(att):
    if not l.strip():
        continue
    d = json.loads(l)
    n += 1
    ids = (
        d.get("lesson_ids")
        or d.get("retrieved_lesson_ids")
        or [x.get("lesson_id") for x in (d.get("retrieved_lessons") or []) if isinstance(x, dict)]
    )
    if ids is None or set(ids) != kept:
        bad += 1
print(f"attempts {n}, wrong-set {bad}")
sys.exit(1 if bad else 0)
PY

  # ------------------------------------------------------------------------------- 3. training pool
  # accepted attempts -> supervised rows (problem prompt without insights -> the solution written
  # with insights); original acceptance grader. [EDIT] one arm only (the harvest with insights); the
  # standard pipeline also builds a pool from bare attempts.
  NAME=edit_${ARM}_qwen27b_${TASK}
  POOLS=$OUT/pools
  POOL=${NAME}_guided
  STAGE=${STAGE:-$OUT/inputs/$POOL}
  mkdir -p "$STAGE"
  "$PY_POOL" "$DISTILL/build_pool.py" --adhoc "$NAME" --adhoc-task "$TASK" \
    --adhoc-model qwen27b --adhoc-guided-dir "$H" --out "$POOLS"
  # the Qwen training rows; MANIFEST.json next to it has the accepted count
  ROWS=$(ls "$POOLS/$NAME/guided"/train_qwen*.jsonl)
  python - "$ROWS" "$STAGE/train.jsonl" <<'PY'
import json, sys

src, out = sys.argv[1:3]
n = 0
with open(out, "w") as f:
    for l in open(src):
        if l.strip():
            f.write(json.dumps({"messages": json.loads(l)["messages"]}, ensure_ascii=False) + "\n")
            n += 1
print(n)
PY

  # ----------------------------------------------------------------------------- 4. LoRA fit + fold
  # The standard Qwen3.8-27B insight-distillation fit, with the settings used for the paper (all of
  # them in ../finetune/qwen/recipe.yaml): rows rendered at low reasoning effort, sequence length
  # 34816, loss on the response only; LoRA rank 32, alpha 64, dropout 0, all linear modules; LR 1e-4
  # constant, no warmup; Adam betas 0.9/0.95, eps 1e-8, weight decay 0; 200 optimizer steps of 16
  # sequences; the seed ($SFT_SEED) sets the data order and the initialisation.
  # The step-200 weights are the model.
  echo "Training rows: $STAGE/train.jsonl   seed: $SFT_SEED   settings: $FINETUNE/qwen/recipe.yaml"
  echo "Run the fit, then run this script again with ITER_DIR=<run>/checkpoints/iter_0000200 to fold the adapter and evaluate the model."
  exit 0
fi
# fold the step-200 adapter into the base weights -> a standalone model directory
MERGED=${MERGED:-$OUT/qwen27b_${TASK}_edit_${ARM}_lr1e-4_r32_hf}
"$PY_FIT" "$QWEN_FOLD" --input-dir "$ITER_DIR" --output-dir "$MERGED" --origin-hf-dir "$QWEN_HF" \
  --force
[ -s "$MERGED/config.json" ] && ls "$MERGED"/*.safetensors >/dev/null

# -------------------------------------------------------------------------- 5. two bare evaluations
# Bare = no insights in the prompt. Four engines of two GPUs each serve the merged model; the CORE
# runner runs in its baseline mode: 10 bare passes over the 100 training problems, then the
# initial evaluation = $VAL_RUNS bare passes over the 100 held-out problems (8 for Matchstick, 10
# for the other two tasks). readout.py uses passes 1-8 of each evaluation; seeds 7 and 8 together
# give 16 grades per problem.
URLS=""
PIDS=()
for i in 0 1 2 3; do
  P=$((26000 + 11 * i))
  CUDA_VISIBLE_DEVICES=$((2 * i)),$((2 * i + 1)) "$PY_SERVE" -m sglang.launch_server \
    --model "$MERGED" "${SERVER_FLAGS[@]}" --host 127.0.0.1 --port $P --tp 2 \
    --dist-init-addr 127.0.0.1:$((P + 2000)) \
    --mem-fraction-static 0.85 >"$OUT/read_srv$i.log" 2>&1 &
  PIDS+=($!)
  URLS="${URLS:+$URLS,}http://127.0.0.1:$P/v1"
  sleep 20
done
for i in 0 1 2 3; do wait_ready "$OUT/read_srv$i.log"; done
for SEED in 7 8; do
  SGLANG_CHAT_TEMPLATE_REASONING_EFFORT=low SGLANG_DEFAULT_TOP_K=20 \
    "$PY_CORE" "$CORE/run_core.py" "${RUN_TASK[@]}" \
    --num-train-items 100 --num-eval-items 100 \
    --model sglang --sglang-model "$MERGED" \
    --max-rollouts 1000 \
    --eval-period 250 --snapshot-period 50 --save-period 50 \
    --run-initial-eval True --run-baseline-train True --num-baseline-train-runs 10 \
    --use-batching-in-baseline-train True --num-baseline-train-batch-calls 64 \
    --baseline-refill-across-passes True \
    --pipeline-eval-mode concurrent \
    --overlap-initial-eval True \
    --num-train-batch-calls 32 \
    --use-batching-in-eval True --num-eval-batch-calls 32 \
    --eval-refill-across-runs True --val-runs 4 \
    --generation-refill True --embed-workers 8 --grade-concurrency 16 \
    --sglang-route-by-prompt True --embed-max-tokens 2048 --disable-streaming True \
    --solve-tokens 32768 --eval-tokens 32768 --reflection-tokens 32768 \
    --temperature 1.0 --solve-temperature 1.0 --reflection-temperature 1.0 --eval-temperature 1.0 \
    --solve-top-p 0.95 --eval-top-p 0.95 --reflection-top-p 0.95 \
    --K-train 25 --K-eval 25 --min-usages 25 \
    --lesson-duplication-threshold 0.95 --lesson-admission-trials 1 \
    --knn-max-z 100 --ucb-beta 0.025 \
    --num-lessons-per-reflection 3 \
    --enable-biased-problem-sampling True --biased-problem-sampling-uniform-mix 0.5 \
    --reflection-reasoning-effort medium \
    --seed $SEED --llm-seed $SEED --run-tag "qwen27b_${TASK}_bare_low_edit_${ARM}_s${SEED}" \
    --max-rollouts 1 --val-runs $VAL_RUNS \
    --sglang-base-url "$URLS"
done
kill "${PIDS[@]}"
# The two run directories (one per seed) each hold validation.jsonl: these are the evaluation files
# that readout.py takes.
