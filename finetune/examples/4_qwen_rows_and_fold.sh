#!/bin/bash
# Qwen3.8-27B: the two steps around the Megatron-Bridge fit.
#   stage:  pool rows -> the trainer's input file
#   fold:   trained LoRA checkpoint -> standalone Hugging Face model
# The fit itself is described in qwen/recipe.yaml and qwen/README.md. Run from finetune/.
set -euo pipefail
STEP=${1:?stage | fold}

case "$STEP" in
stage)
  ROWS=${ROWS:?train_qwen.jsonl of the pool (../distill/build_pool.py)}
  STAGED=${STAGED:?output file, e.g. work/qwen_inputs/<pool>/train.jsonl}
  mkdir -p "$(dirname "$STAGED")"
  python - "$ROWS" "$STAGED" <<'PY'
import json, sys

src, out = sys.argv[1:3]
n = 0
with open(out, "w") as f:
    for line in open(src):
        if line.strip():
            f.write(
                json.dumps({"messages": json.loads(line)["messages"]}, ensure_ascii=False) + "\n"
            )
            n += 1
print(n, "rows")
PY
  ;;
fold)
  ITER_DIR=${ITER_DIR:?step-200 checkpoint directory of the fit (.../checkpoints/iter_0000200)}
  QWEN_HF=${QWEN_HF:?Qwen3.8-27B full-precision weights (the base of the fit)}
  MERGED=${MERGED:?output model directory}
  # needs the training environment and the miles tools directory (L2W_TORCH_DIST_TOOLS),
  # see qwen/README.md
  python qwen/convert_torch_dist_lora_to_hf.py --input-dir "$ITER_DIR" --output-dir "$MERGED" \
    --origin-hf-dir "$QWEN_HF" --force
  python -c \
    "import json, sys; d = json.load(open(sys.argv[1])); print('folded modules:', d['modules']); sys.exit(0 if d['modules'] > 0 else 1)" \
    "$MERGED/LORA_FOLD.json"
  python qwen/check_lora_fold.py "$QWEN_HF" "$MERGED"
  ;;
esac
