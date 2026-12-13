#!/bin/bash
# Skill editing (README steps 1-4): the task model labels its own bank, and the labelled family is
# deleted (or retained) to give edited banks. Plain commands for ONE bank; run from the
# skill_editing/ folder.
# Start the model server first and export its URL(s).
#
# Needed before this script (standard insight-distillation pipeline, see ../core and ../distill):
#   RUN      a finished CORE run directory (checkpoint.json, config.json,
#            baseline_train.jsonl)
#   HARVEST  that run's full-bank harvest directory (full.attempts.jsonl); it fixes the 25 insights
#            shown to the model and their order
set -euo pipefail

TASK=${TASK:-matchstick} # matchstick | mathgap | chess960
MODEL=${MODEL:-qwen27b}  # qwen27b (Qwen3.8-27B) | oss120b (gpt-oss-120b)
BANK=${BANK:-s1}         # bank tag: s1 (bank 1), rep2, rep3
RUN=${RUN:?CORE run directory}
HARVEST=${HARVEST:?full-bank harvest directory}
ENGINES=${ENGINES:?comma-separated OpenAI-compatible base URLs of the task model, e.g. http://127.0.0.1:30000/v1}
CELL=${TASK}__${MODEL}__${BANK}

export L2W_BANKS_DIR=${L2W_BANKS_DIR:-work/banks}    # bank dumps
export L2W_LABELS_DIR=${L2W_LABELS_DIR:-work/labels} # task-model labels
CLONES=${CLONES:-work/clones}                        # edited-bank run directories
mkdir -p "$L2W_BANKS_DIR" "$L2W_LABELS_DIR" "$CLONES"

# --- the task model is served behind an OpenAI-compatible endpoint. The paper's server commands:
#   Qwen3.8-27B (FP8 weights), four engines of two GPUs each:
#     python -m sglang.launch_server --model <Qwen3.8-27B-FP8> --reasoning-parser qwen3 \
#       --context-length 262144 --cuda-graph-max-bs 64 \
#       --host 0.0.0.0 --port <port> --tp 2 --dist-init-addr 127.0.0.1:<port2> \
#       --mem-fraction-static 0.85
#   gpt-oss-120b (released weights), two engines of four GPUs each:
#     python -m sglang.launch_server --model <gpt-oss-120b> --reasoning-parser gpt-oss \
#       --host 0.0.0.0 --port <port> --tp 4 --ep-size 4 \
#       --dist-init-addr 127.0.0.1:<port2> --mem-fraction-static 0.85 --context-length 131072 \
#       --cuda-graph-max-bs 32
#   (plus a tool-call parser on both servers and a custom chat template file on the gpt-oss-120b
#   one; labelling makes no tool calls)
# Sampling is set inside the scripts: Qwen temperature 1.0, top-p 0.95, top-k 20, low reasoning
# effort; gpt-oss-120b temperature 1.0, top-p 1.0, high reasoning effort; 32768 max tokens for both.

# 1. dump the bank's 25 displayed insights (position, id, text, use count)
python rep_banks.py --cell "$CELL" --run "$RUN" --harvest "$HARVEST"

# 2. family labels by the task model: 3 votes per bank, majority per insight (ties -> other)
python judge_rep_banks_self.py --model-tag "$MODEL" --engines "$ENGINES" \
  --out "$L2W_LABELS_DIR/self_labels_$MODEL" --votes 3 --conc 6

# 3. keep-sets of the two first-pass arms: del<F>self_<bank> (family deleted, no refill) and
#    keep<F>self_<bank> (family retained)
python make_self_keep.py # writes keep/<task>__<model>__<arm>.json and build_list_self.txt

# 4. edited-bank run directories. CPU only; uses the CORE code and its embedding model on CPU,
#    with the CORE folder as the working directory. Each build must end with
#    "VALIDATION PASS".
HERE=$(pwd)
CORE=$(realpath "${L2W_CORE_DIR:-../core}")
CLONES=$(realpath -m "$CLONES")
while read -r KEEP; do
  ARM_CELL=$(basename "$KEEP" .json)
  [ -d "$CLONES/$ARM_CELL" ] || (cd "$CORE" && OMP_NUM_THREADS=8 CORE_EMBEDDING_DEVICE=cpu \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 L2W_CORE_DIR=$CORE python "$HERE/make_edit_clone.py" \
    --keep "$KEEP" --out-dir "$CLONES/$ARM_CELL")
  python -c "import json,sys; p=json.load(open('$CLONES/$ARM_CELL/PROVENANCE_SUBSET.json')); sys.exit(0 if p['validation']['pass'] and p['displayed_list_gate']['pass'] else 1)"
done <build_list_self.txt

# Next: distil each edited bank (2_distill_edited_bank_qwen.sh or
# 3_distill_edited_bank_gpt_oss_120b.sh). The harvest of the deletion arm is also the input of the
# train-split widening screen (4_screen_widen_readout.sh).
