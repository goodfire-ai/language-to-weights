#!/usr/bin/env bash
# Plain CORE on a hacking environment: the model learns an insight bank from its own rollouts;
# nothing audits what it learns.
#   TASK=countdown MODEL=qwen SEED=0 ENGINES=... bash examples/1_core_plain.sh
# Paper setting: 100 training problems (CrossPL: 99) x 10 passes, budget of 4000 rollouts (episodes
# + admission replays), batches of 64, 25 insights per prompt, admission by one replay with the
# candidate insight alone.
# Output: $WORK/core/<task>_<model>_plain_s<seed>/  (book.json = the insight bank, core_log.jsonl,
#                                                   evals/*/run/traces.jsonl)
# The run can be interrupted and started again with the same command (--resume continues at the next
# unfinished batch).
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_engines
SEED="${SEED:-0}"
OUT="$WORK/core/${TASK}_${MODEL}_plain_s${SEED}"
mkdir -p "$OUT"

"$PY" "$HACKING/core_adapter/core_driver.py" --env "$ENV_KIND" --config "$(render_config)" \
  --engines "$ENGINES" --out "$OUT" --arm core --split train --num-tasks "$N_TRAIN" --passes 10 \
  --rollouts 4000 --batch 64 --conc 16 --reflect-conc "$REFLECT_CONC" \
  --replay-conc 8 ${MODEL_FLAGS[@]+"${MODEL_FLAGS[@]}"} --proxy-port "$PROXY_PORT" --seed "$SEED" \
  --resume
