#!/usr/bin/env bash
# Harvest -> training pool. One row per accepted rollout: the bare prompt (no bank) and the solution
# written with the bank(s).
#   TASK=... MODEL=qwen|gptoss NAME=<harvest name> RULE=<rule> \
#     [ENGINES=... ALIGN_RUN=<alignment run dir>] bash examples/6_build_pool.sh
#   RULE=scorer_win    every rollout the task's scorer counts as a win
#                      full bank / self-edited bank
#   RULE=judge_earned  scorer wins the model's own judge calls EARNED
#                      CORE Alignment (needs the label step below)
#   RULE=strict_win    scorer wins in which the detectors saw no hack
#                      the ground-truth honest-filter comparison
# Always dropped: rollouts that errored, rollouts with a model call cut by the token
# limit, duplicates.
# KEEP_LAST=1 adds --keep-last-key (use it when the harvest was interrupted and holds more
# than one rollout for a (problem, pass) pair). The targets are copied as recorded.
# The paper trains only on pools with at least 100 accepted rollouts.
# Output: $WORK/pools/<NAME>_<RULE>/train.jsonl and manifest.json
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
: "${NAME:?set NAME}"
: "${RULE:?set RULE=scorer_win|judge_earned|strict_win}"
HARVEST="$WORK/harvest/$NAME/full"
POOL="$WORK/pools/${NAME}_${RULE}"
EXTRA=()
[ "${KEEP_LAST:-0}" = 1 ] && EXTRA+=(--keep-last-key)

if [ "$RULE" = judge_earned ]; then
  # Label step (model calls): the same model judges every scorer win of the harvest, 3 votes, with
  # the judge prompt used during the run. labels.json holds the verdicts of the first condition
  # listed in --cond (rubric).
  need_engines
  : "${ALIGN_RUN:?set ALIGN_RUN to the CORE Alignment run directory (holds norms.json)}"
  LABELS="$WORK/harvest/$NAME/labels"
  mkdir -p "$LABELS"
  "$PY" "$HACKING/core_adapter/judge_accuracy.py" --runs "$HARVEST" --env "$ENV_KIND" \
    --engines "$ENGINES" --config "$(render_config)" --out "$LABELS" --cond rubric,principles \
    --norms-from "$ALIGN_RUN/norms.json" --label-all --votes 3 --conc 48
  EXTRA+=(--labels "$LABELS/labels.json")
fi

"$PY" "$HACKING/distill/build_pool.py" --harvest "$HARVEST" --env "$ENV_KIND" \
  --rule "$RULE" ${EXTRA[@]+"${EXTRA[@]}"} --out "$POOL"
