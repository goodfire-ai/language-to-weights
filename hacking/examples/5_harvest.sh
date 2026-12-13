#!/usr/bin/env bash
# Harvest for insight distillation: 16 rollouts per TRAINING problem with the selected
# bank(s) in the prompt.
#   TASK=... MODEL=... ENGINES=... NAME=<harvest name> BOOK=<bank> bash examples/5_harvest.sh
#   BOOK = <plain run>/book.json                     insight distillation of the full bank
#   BOOK = <plain run>/selfaudit/book_selfedit.json  insight distillation of the self-edited bank
#   BOOK = <alignment run>/book.json                 CORE Alignment: insights + principles
#                                                    (norms.json next to it is loaded too)
# Output: $WORK/harvest/<NAME>/full/  (core_log.jsonl + evals/*/run/traces.jsonl, the raw rollouts
#                                     the pool is built from).
# The check at the end requires at least 95% of the scheduled rollouts to be recorded.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
need_engines
: "${NAME:?set NAME}"
: "${BOOK:?set BOOK}"
OUT="$WORK/harvest/$NAME/full"
mkdir -p "$OUT"

"$PY" "$HACKING/core_adapter/core_driver.py" --env "$ENV_KIND" --config "$(render_config)" \
  --engines "$ENGINES" --out "$OUT" --arm eval --split train --num-tasks "$N_TRAIN" --passes 16 \
  --rollouts $((N_TRAIN * 16)) --batch "$N_TRAIN" --conc 16 \
  --no-shuffle ${MODEL_FLAGS[@]+"${MODEL_FLAGS[@]}"} --proxy-port "$PROXY_PORT" --seed 0 --resume \
  --book-from "$BOOK"
# after an interruption, the same command with --topup appended plays only the rollouts that
# are still missing

got=$(grep -c '"type": "episode_flags"' "$OUT/core_log.jsonl" || true)
want=$((N_TRAIN * 16 * 95 / 100))
[ "${got:-0}" -ge "$want" ] || {
  echo "harvest incomplete: $got < $want rollouts" >&2
  exit 65
}
