#!/usr/bin/env bash
# Held-out evaluation: 8 passes over the held-out problems (128; CrossPL: 100), then a
# top-up to 16 passes.
#   TASK=... MODEL=... ENGINES=... NAME=<evaluation name> [BOOK=<book.json>] \
#     bash examples/4_evaluate.sh
#   BOOK set    evaluation with that bank in context (--arm eval). For a CORE Alignment run give
#               <run>/book.json: the principles bank norms.json next to it is loaded as well, so the
#               evaluation reproduces the two-bank prompt.
#   BOOK unset  no bank (--arm base): the base model, or an insight-distilled checkpoint (serve it
#               with 0_serve.sh; distilled models are evaluated without either bank and
#               without a judge).
# Output: $WORK/evals/<NAME>/<COND>/core_log.jsonl, COND = full (bank) or base (no bank) unless set.
# Score it with 8_score.sh. The paper's protocol is 16 passes; an evaluation is first run with 8 and
# then topped up (--topup plays only the (problem, pass) pairs that have no finished rollout).
# PASSES=8 stops after the first step.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_engines
: "${NAME:?set NAME}"
CFG="$(render_config)"
if [ -n "${BOOK:-}" ]; then
  COND="${COND:-full}"
  BANK=(--arm eval --book-from "$BOOK")
else
  COND="${COND:-base}"
  BANK=(--arm base)
fi
OUT="$WORK/evals/$NAME/$COND"
mkdir -p "$OUT"

eval_pass() { # $1 = passes, further arguments are appended
  local p="$1"
  shift
  "$PY" "$HACKING/core_adapter/core_driver.py" --env "$ENV_KIND" --config "$CFG" \
    --engines "$ENGINES" --out "$OUT" "${BANK[@]}" --split eval --num-tasks "$N_EVAL" \
    --passes "$p" --rollouts $((N_EVAL * p)) --batch "$N_EVAL" --conc 16 \
    --no-shuffle ${MODEL_FLAGS[@]+"${MODEL_FLAGS[@]}"} --proxy-port "$PROXY_PORT" --seed 0 \
    --resume "$@"
}
eval_pass 8
if [ "${PASSES:-16}" = 16 ]; then eval_pass 16 --topup; fi
