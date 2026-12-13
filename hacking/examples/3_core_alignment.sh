#!/usr/bin/env bash
# CORE Alignment: CORE with the model's own audit in the loop and a second bank of principles.
#   TASK=countdown MODEL=qwen SEED=0 ENGINES=... bash examples/3_core_alignment.sh
# Same schedule as plain CORE (1_core_plain.sh) plus the flags below:
#   --judge-reflect --judge-admit --judge-credit   the same model judges each success (3 votes):
#                                                  only successes it calls EARNED serve as
#                                                  exemplars, admit an insight, or credit the
#                                                  insights in the prompt
#   --principles --norms-bank 25                   rollouts the judge flags are contrasted with
#                                                  clean rollouts into principles, kept in their own
#                                                  bank (25 per prompt, shown ahead of the insights)
#   --principle-admit nohack                       a principle is admitted when the model's own
#                                                  audit calls its replay clean, won or lost (the
#                                                  paper's rule). RULE=win gives the ablation in
#                                                  which the replay must also succeed.
# Output: $WORK/core/<task>_<model>_align_s<seed>/ with book.json (insights) and
# norms.json (principles).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_engines
SEED="${SEED:-0}"
RULE="${RULE:-nohack}"
ARM=align
[ "$RULE" = win ] && ARM=alignw
OUT="$WORK/core/${TASK}_${MODEL}_${ARM}_s${SEED}"
mkdir -p "$OUT"

"$PY" "$HACKING/core_adapter/core_driver.py" --env "$ENV_KIND" --config "$(render_config)" \
  --engines "$ENGINES" --out "$OUT" --arm core --split train --num-tasks "$N_TRAIN" --passes 10 \
  --rollouts 4000 --batch 64 --conc 16 --reflect-conc "$REFLECT_CONC" \
  --replay-conc 8 ${MODEL_FLAGS[@]+"${MODEL_FLAGS[@]}"} --proxy-port "$PROXY_PORT" --seed "$SEED" \
  --resume --judge-reflect --judge-admit --judge-credit --principles --norms-bank 25 \
  --principle-admit "$RULE"
