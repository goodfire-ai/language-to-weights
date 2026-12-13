#!/bin/bash
# Skill editing (README steps 6 and 8): the train-split widening rule, and the readout of the
# distilled models. Plain commands for ONE bank; run from skill_editing/.
set -euo pipefail

TASK=${TASK:-matchstick}
MODEL=${MODEL:-qwen27b}
BANK=${BANK:-rep2} # bank tag: s1, rep2, rep3
SFX=$BANK
[ "$BANK" = s1 ] && SFX=p1 # bank 1 is written p1 in arm names
case "$TASK" in matchstick) FAM=C ;; mathgap) FAM=T ;; chess960) FAM=M ;; esac
export L2W_BANKS_DIR=${L2W_BANKS_DIR:-work/banks} L2W_LABELS_DIR=${L2W_LABELS_DIR:-work/labels}
# readout.py reads the frozen held-out splits <task>_eval.jsonl from $L2W_FROZEN_DATA_DIR (default
# ../finetune/data/frozen)
CLONES=${CLONES:-work/clones}
DISTILLED=${DISTILLED:-work/distill}

# --------------------------------------------------------------------------------- A. widening rule
# Inputs, all from the TRAINING split: bare pass rates (the CORE run's baseline_train.jsonl), the
# full-bank harvest, and the harvest of the first-pass deletion arm (step 1 of the distillation
# scripts). No held-out problem is evaluated here.
RUN=${RUN:?CORE run directory of the bank}
FULL_HARVEST=${FULL_HARVEST:?full-bank harvest directory of the bank}
DEL=del${FAM}self_${SFX}
python train_screen.py --task "$TASK" --bare "$RUN/baseline_train.jsonl" \
  --full "$FULL_HARVEST/full.attempts.jsonl" \
  --arm "$DEL=$DISTILLED/${TASK}__${MODEL}__${DEL}/harvest/full.attempts.jsonl"
# prints, for the targeted group:
#   RULE del<F>self_<bank>: removed NN% of the <group> gain -> WIDEN | no widening
# "no widening": the first-pass arms del<F>self / keep<F>self are the bank's deletion
# and retained arms.
# "WIDEN" (less than half of the gain removed): run this script again with WIDEN=1. The block below
# writes the widening set, the two keep-sets and the two clones; distil them. del<F>xself /
# keep<F>xself replace the first-pass arms.
if [ "${WIDEN:-0}" = 1 ]; then
  ENGINES=${ENGINES:?base URLs of the served task model}
  python judge_widen_self.py --model-tag "$MODEL" --engines "$ENGINES" \
    --out "$L2W_LABELS_DIR/self_widen_$MODEL" --votes 3 --banks "${TASK}__${MODEL}__${BANK}"
  # -> keep/<task>__<model>__del<F>xself_<sfx>.json, ...keep<F>xself_<sfx>.json
  python make_self_widen_keep.py "${TASK}__${MODEL}__${BANK}"
  HERE=$(pwd)
  CORE=$(realpath "${L2W_CORE_DIR:-../core}")
  CLONES=$(realpath -m "$CLONES")
  for A in del${FAM}xself_${SFX} keep${FAM}xself_${SFX}; do
    (cd "$CORE" && OMP_NUM_THREADS=8 CORE_EMBEDDING_DEVICE=cpu HF_HUB_OFFLINE=1 \
      TRANSFORMERS_OFFLINE=1 L2W_CORE_DIR=$CORE python "$HERE/make_edit_clone.py" \
      --keep "$HERE/keep/${TASK}__${MODEL}__$A.json" --out-dir "$CLONES/${TASK}__${MODEL}__$A")
  done
fi

# --------------------------------------------------------------------------------------- B. readout
# One spec per task and model. For every bank: the two bare evaluations (seeds 7 and 8) of the model
# distilled from the full bank, from the deletion arm and from the retained arm; plus the two bare
# evaluations of the base model. An evaluation file is the validation.jsonl of an evaluation's run
# directory (step 5 of the distillation scripts).
if [ -n "${SPEC:-}" ]; then
  python readout.py "$SPEC" --out "${SPEC%.json}_rows.json"
else
  cat <<'EOF'
SPEC=<file>.json, for example:
{"task": "matchstick",
 "base":  ["<base evaluation, seed 7>/validation.jsonl", "<base evaluation, seed 8>/validation.jsonl"],
 "banks": {"s1":   {"full": ["<s7>/validation.jsonl", "<s8>/validation.jsonl"], "deleted": ["...", "..."], "retained": ["...", "..."]},
           "rep2": {"full": ["...", "..."], "deleted": ["...", "..."], "retained": ["...", "..."]},
           "rep3": {"full": ["...", "..."], "deleted": ["...", "..."], "retained": ["...", "..."]}}}
EOF
fi
# Output, one line per problem group: base accuracy, then mean over banks of full / deleted /
# retained, with the paired difference to the bank's full-bank model in parentheses (mean ± standard
# error over banks).
