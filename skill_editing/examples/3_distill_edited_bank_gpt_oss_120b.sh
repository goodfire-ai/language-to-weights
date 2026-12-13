#!/bin/bash
# Skill editing (README steps 5 and 7, gpt-oss-120b): insight distillation of ONE edited bank, then
# two bare evaluations of the distilled model.
# Everything runs locally with the Hugging Face / PEFT trainer in ../finetune. Lines marked [EDIT]
# differ from the standard gpt-oss-120b insight distillation. Plain commands, one after another; run
# from skill_editing/.
#
#   harvest (model reads the edited bank) -> gate -> training pool -> LoRA fit + merge
#   -> 2 bare evaluations
#
# [EDIT] The full-bank reference of each bank is distilled with THIS script too, so that all three
# models of a bank (full, deleted, retained) come from one training and serving path. Its edited
# bank keeps all 25 insights (arm name full25_<bank>):
#   python - <<PY
#   import json; b = json.load(open("$L2W_BANKS_DIR/<task>__oss120b__<bank>.json"));
#   ids = [i["id"] for i in b["insights"]]
#   json.dump({"cell": "<task>__oss120b__full25_<bank>", "task": b["task"], "model": "oss120b",
#              "source_run": b["source_run"],
#              "definition": "full bank reference (all 25 displayed)", "deleted_positions": [],
#              "deleted_ids": [], "kept_positions": list(range(1, 26)), "kept_ids": ids},
#             open("keep/<task>__oss120b__full25_<bank>.json", "w"), indent=1)
#   PY
#   python make_edit_clone.py --keep keep/<task>__oss120b__full25_<bank>.json \
#     --out-dir work/clones/<task>__oss120b__full25_<bank>
set -euo pipefail

TASK=${TASK:-matchstick} # matchstick | mathgap | chess960
ARM=${ARM:?arm name, e.g. delCself_p1 or full25_rep2}
CELL=${TASK}__oss120b__${ARM}
CLONE=${CLONES:-work/clones}/$CELL # edited-bank run directory (make_edit_clone.py)
OUT=${OUT:-work/distill/$CELL}
mkdir -p "$OUT"
OSS_RELEASED=${OSS_RELEASED:?gpt-oss-120b as released (served for the harvest)}
OSS_HF=${OSS_HF:?gpt-oss-120b weights directory loaded by the trainer}
DISTILL=${DISTILL:-../distill}
FINETUNE=${FINETUNE:-../finetune}
CORE=${CORE:-../core}

# One interpreter per environment; each defaults to `python`.
PY_SERVE=${PY_SERVE:-python}     # SGLang
PY_HARVEST=${PY_HARVEST:-python} # harvest client: ../distill/requirements.txt
PY_POOL=${PY_POOL:-python}       # pool builder: ../finetune/requirements.txt
PY_FIT=${PY_FIT:-python}         # trainer: ../finetune/requirements-gpt-oss.txt
PY_CORE=${PY_CORE:-python}       # CORE runner: ../core/requirements.txt

# fine-tuning seed of the bank
case "$ARM" in *_rep2) SFT_SEED=1235 ;; *_rep3) SFT_SEED=1236 ;; *) SFT_SEED=1234 ;; esac
# per-task flags of the harvest (../distill/harvest.py) and of the runner
case "$TASK" in
matchstick)
  HARV_TASK=(--matchstick-mode default)
  RUN_TASK=(--task matchstick --matchstick-mode default)
  ;;
mathgap)
  HARV_TASK=()
  RUN_TASK=(--task mathgap)
  ;;
chess960)
  HARV_TASK=()
  RUN_TASK=(--task chess960)
  ;;
esac
wait_ready() { until grep -q 'ready to roll' "$1"; do sleep 10; done; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CORE_EMBEDDING_DEVICE=cpu OMP_NUM_THREADS=8 \
  MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false

# --------------------------------------------------------------------------------------- 1. harvest
python -c "import json,sys; p=json.load(open('$CLONE/PROVENANCE_SUBSET.json')); sys.exit(0 if p['validation']['pass'] and p['displayed_list_gate']['pass'] else 1)"
H=$OUT/harvest
mkdir -p "$H"
PORT=${PORT:-30400}
# the released (quantized) model on four GPUs
"$PY_SERVE" -m sglang.launch_server --model "$OSS_RELEASED" --reasoning-parser gpt-oss \
  --host 127.0.0.1 --port $PORT --tp 4 --ep-size 4 --dist-init-addr 127.0.0.1:$((PORT + 2600)) \
  --mem-fraction-static 0.85 --context-length 131072 --cuda-graph-max-bs 32 >"$H/serve.log" 2>&1 &
SERVER=$!
wait_ready "$H/serve.log"
# 16 attempts on each of the 100 training problems, high reasoning effort (sent by the client),
# temperature 1.0, top-p 1.0. [EDIT] --source-run is the edited clone instead of the
# CORE run: retrieval (K=25, min 25 uses) returns exactly the kept insights.
# [EDIT] --max-tokens 29000; training rows are capped at 28000 tokens.
SGLANG_REASONING_EFFORT=high PYTHONPATH=$CORE/src \
  "$PY_HARVEST" "$DISTILL/harvest.py" --task "$TASK" --model-family gpt-oss \
  --base-url http://127.0.0.1:$PORT/v1 --model "$OSS_RELEASED" --source-run "$CLONE" \
  "${HARV_TASK[@]}" --max-tokens 29000 --temperature 1.0 --top-p 1.0 --min-usages 25 --target-k 25 \
  --n-samples 16 --concurrency 32 --out "$H/full" >"$H/full.log" 2>&1
kill $SERVER

# ---------------------------------------------------------------------------------- 2. gate  [EDIT]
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
    ids = d.get("lesson_ids")
    if ids is None or set(ids) != kept:
        bad += 1
print(f"attempts {n}, wrong-set {bad}")
sys.exit(1 if bad else 0)
PY

# --------------------------------------------------------------------------------- 3. training pool
# accepted attempts -> supervised rows (problem prompt without insights -> the solution written with
# insights); original acceptance grader. [EDIT] one arm only (the harvest with insights); the
# standard pipeline also builds a pool from bare attempts.
NAME=edit_${ARM}_oss120b_${TASK}
POOLS=$OUT/pools
"$PY_POOL" "$DISTILL/build_pool.py" --adhoc "$NAME" --adhoc-task "$TASK" \
  --adhoc-model oss120b --adhoc-guided-dir "$H" --out "$POOLS"
ROWS=$POOLS/$NAME/guided/train_oss_hf.jsonl
[ -s "$ROWS" ]

# ------------------------------------------------------------------------------ 4. LoRA fit + merge
# [EDIT] the local trainer (eight GPUs, peft 0.20.0) is used for every model of a bank (the standard
#        gpt-oss-120b pipeline fine-tunes through a hosted API, see ../finetune), with
#        LORA_ALPHA=32. LoRA on the attention
#        projections and the expert matrices (broad), rank 32, dropout 0; LR 3e-5 constant, no
#        warmup; Adam betas 0.9/0.95, eps 1e-8, weight decay 0; 200 optimizer steps of 16 sequences;
#        rows longer than 28000 tokens dropped.
#        MERGE_OUT = the adapter merged into the full-precision weights, a standalone model
#        directory.
MERGED=$OUT/gpt-oss-120b_edit_${TASK}_${ARM}
HF_DIR=$OSS_HF TRAIN_JSONL=$ROWS OUT_DIR=$OUT/lora MERGE_OUT=$MERGED LORA_TARGETS=broad \
  LORA_RANK=32 LORA_ALPHA=32 LR=3e-5 MAX_STEPS=200 GRAD_ACC=16 BATCH=1 SEED=$SFT_SEED \
  SAVE_EVERY=50 MAXLEN=28000 ATTN_IMPL=flash_attention_3 GPU_CAP_GIB=36 CHUNKED_CE=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY_FIT" "$FINETUNE/hf_lora_train.py" 2>&1 |
  tee -a "$OUT/lora_train.log"
[ -s "$OUT/lora/adapter_final/adapter_model.safetensors" ]
[ -s "$MERGED/model.safetensors.index.json" ]

# -------------------------------------------------------------------------- 5. two bare evaluations
# Bare = no insights in the prompt. The merged full-precision model is served on eight GPUs; the
# CORE runner runs in its baseline mode: 10 bare passes over the 100 training problems, then the
# initial evaluation = 10 bare passes over the 100 held-out problems. readout.py uses passes 1-8 of
# each evaluation; seeds 7 and 8 together give 16 grades per problem. Token cap 29000.
# The base-model column of the readout is the same evaluation of the unmerged
# full-precision base weights.
RPORT=${RPORT:-23000}
"$PY_SERVE" -m sglang.launch_server --model "$MERGED" --reasoning-parser gpt-oss --host 127.0.0.1 \
  --port $RPORT --tp 8 --dist-init-addr 127.0.0.1:$((RPORT + 2000)) --mem-fraction-static 0.85 \
  --context-length 131072 --cuda-graph-max-bs 64 --watchdog-timeout 3600 >"$OUT/read_srv.log" 2>&1 &
SERVER=$!
wait_ready "$OUT/read_srv.log"
for SEED in 7 8; do
  SGLANG_REASONING_EFFORT=high SGLANG_STREAM_INCLUDE_USAGE=1 \
    "$PY_CORE" "$CORE/run_core.py" "${RUN_TASK[@]}" --num-train-items 100 \
    --num-eval-items 100 --model sglang --sglang-model "$MERGED" \
    --max-rollouts 1000 --eval-period 250 --snapshot-period 50 --save-period 50 \
    --run-initial-eval True --run-baseline-train True --num-baseline-train-runs 10 \
    --use-batching-in-baseline-train True --num-baseline-train-batch-calls 32 \
    --baseline-refill-across-passes True --pipeline-eval-mode concurrent \
    --overlap-initial-eval True --num-train-batch-calls 24 \
    --use-batching-in-eval True --num-eval-batch-calls 32 --eval-refill-across-runs True \
    --val-runs 4 --generation-refill True --embed-workers 8 --grade-concurrency 16 \
    --embed-process-pool 8 --sglang-route-by-prompt True \
    --embed-max-tokens 2048 --disable-streaming True --solve-tokens 29000 --eval-tokens 29000 \
    --reflection-tokens 29000 --temperature 1.0 --solve-temperature 1.0 \
    --reflection-temperature 1.0 --eval-temperature 1.0 --solve-top-p 1.0 --eval-top-p 1.0 \
    --reflection-top-p 1.0 --K-train 25 --K-eval 25 --min-usages 25 \
    --lesson-duplication-threshold 0.95 --lesson-admission-trials 1 --knn-max-z 100 \
    --ucb-beta 0.025 \
    --num-lessons-per-reflection 3 --enable-biased-problem-sampling True \
    --biased-problem-sampling-uniform-mix 0.5 --seed $SEED --llm-seed $SEED \
    --run-tag "oss120b_${TASK}_bare_edit_${ARM}_s${SEED}" --max-rollouts 1 --val-runs 10 \
    --sglang-base-url "http://127.0.0.1:$RPORT/v1"
done
kill $SERVER
# The two run directories (one per seed) each hold validation.jsonl: these are the evaluation files
# that readout.py takes.
