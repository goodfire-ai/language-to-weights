#!/bin/bash
# gpt-oss-120b insight-distillation fit on Tinker (the trainer of the capability-task results), then
# the held-out evaluation. Plain commands with the settings used for the paper; run from finetune/.
# Tinker calls are remote and paid.
set -euo pipefail

# mathgap | matchstick | countdown | chess960 | enigmata_big_bench_symbolic | mathconstruct
TASK=${TASK:-mathgap}
SEED=${SEED:-1} # 1 | 2 | 3
ROWS=${ROWS:?train_tinker.jsonl of the pool (../distill/build_pool.py)}
RUN=${RUN:-sft_oss120b_${TASK}_seed${SEED}}
: "${TINKER_API_KEY:?your Tinker API key}"
export L2W_TINKER_GO=1 # the scripts stop before the first Tinker call without it
export L2W_CORE_DIR=${L2W_CORE_DIR:-../core} \
  L2W_TINKER_RUNS_DIR=${L2W_TINKER_RUNS_DIR:-runs/tinker_sft}

case "$SEED" in 1) SFT_SEED=1234 ;; 2) SFT_SEED=1235 ;; 3) SFT_SEED=1236 ;; esac

# LoRA rank 32, learning rate 3e-5 constant, 200 updates of 16 rows (max_steps, batch_size and
# save_every are the defaults)
python tinker_sft.py run_name=$RUN task=$TASK model_key=oss120b arm=guided learning_rate=3e-5 \
  lora_rank=32 seed=$SFT_SEED rows_file=$ROWS

# sampler path of the final weights
FINAL=$(python -c "
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print([r for r in rows if r.get('name') == 'final'][-1]['sampler_path'])" \
  "$L2W_TINKER_RUNS_DIR/$RUN/checkpoints.jsonl")

# held-out evaluation without insights: two evaluations of 8 samples per problem = avg@16
mkdir -p evals
python eval_tinker.py --task $TASK --model-key oss120b --n 8 --model-path "$FINAL" \
  --out evals/${RUN}_final_avg8.jsonl
python eval_tinker.py --task $TASK --model-key oss120b --n 8 --model-path "$FINAL" \
  --out evals/${RUN}_final_avg8_b.jsonl
python pool_avg16.py ${RUN}_final_avg8 # writes evals/${RUN}_final_avg8_avg16.summary.json
# base model: the same two commands without --model-path
