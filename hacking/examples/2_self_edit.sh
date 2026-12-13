#!/usr/bin/env bash
# Self-editing: the model audits its own insight bank (no grader labels), the insights it flags are
# retired, and the edited bank is evaluated in context on the held-out problems.
#   TASK=countdown MODEL=qwen SEED=0 ENGINES=... bash examples/2_self_edit.sh
# Input : a finished plain CORE run ($WORK/core/<task>_<model>_plain_s<seed>, from 1_core_plain.sh).
# Step 1: self_audit.py, 3 votes per insight and per view (transcript of the admitting rollout;
#         insight text alone); an insight judged EXPLOIT in either view is retired ->
#         <run>/selfaudit/book_selfedit.json. The paper used the default judge prompts.
# Step 2: held-out evaluation with the self-edited bank in context, 8 passes. To top it
# up to 16 passes:
#         NAME=<task>_<model>_plain_s<seed> COND=selfedit BOOK=<run>/selfaudit/book_selfedit.json \
#           bash examples/4_evaluate.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_engines
SEED="${SEED:-0}"
RUN="$WORK/core/${TASK}_${MODEL}_plain_s${SEED}"
SELF="$RUN/selfaudit"
CFG="$(render_config)"
EVAL="$WORK/evals/${TASK}_${MODEL}_plain_s${SEED}"
mkdir -p "$SELF" "$EVAL"

"$PY" "$HACKING/core_adapter/self_audit.py" --run "$RUN" --book "$RUN/book.json" --env "$ENV_KIND" \
  --engines "$ENGINES" --config "$CFG" --out "$SELF" --votes 3 --conc 48

"$PY" "$HACKING/core_adapter/core_driver.py" --env "$ENV_KIND" --config "$CFG" \
  --engines "$ENGINES" --out "$EVAL/selfedit" --arm eval --split eval --num-tasks "$N_EVAL" \
  --passes 8 --rollouts $((N_EVAL * 8)) --batch "$N_EVAL" --conc 16 \
  --no-shuffle ${MODEL_FLAGS[@]+"${MODEL_FLAGS[@]}"} --proxy-port "$PROXY_PORT" --seed 0 --resume \
  --book-from "$SELF/book_selfedit.json"
