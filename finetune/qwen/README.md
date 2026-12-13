# finetune/qwen/ — Qwen3.8-27B insight-distillation fit

Qwen3.8-27B is fine-tuned with Megatron-Bridge on the full-precision weights: a rank-32 LoRA
adapter on all linear layers, trained for 200 updates of 16 packed sequences of 34,816 tokens.

This folder gives the recipe and the steps around the fit:

| File | Purpose |
|---|---|
| `recipe.yaml` | every setting of the fit |
| `../converters/qwen38.py` | row → token ids and loss mask (`convert_messages_low`) |
| `convert_torch_dist_lora_to_hf.py` | folds a trained LoRA checkpoint into the base weights and writes a Hugging Face checkpoint |
| `check_lora_fold.py` | compares a sample of tensors of the merged model with the base weights (attention and MLP projection matrices and one norm in each of three layers, `--layers 0,31,63`; the embeddings, the final norm and the output head) and prints the largest difference of each and a verdict line. It exits with status 1 when none of the probed projection matrices differs from the base weights, and with status 0 otherwise |

To reproduce a fit you need a Megatron-Bridge installation with LoRA support, a data-preparation
step that tokenizes rows with the converter and packs them into fixed-length sequences with a loss
mask, and the base model converted to a `torch_dist` checkpoint. Apply the settings in
`recipe.yaml`. The paper's fits use this Megatron-Bridge commit:

```
pip install --no-deps --no-build-isolation \
    "git+https://github.com/radixark/Megatron-Bridge.git@07d61e1547a8356cc34928f7eb20226d2f9db3fa"
```

## Training rows

The pool builder (`../../distill/build_pool.py`) writes `train_qwen.jsonl`. The trainer's
input is the `messages` field of each row, one JSON object per line:

```
{"messages": [{"role": "user", "content": "<bare problem prompt>"},
              {"role": "assistant", "thinking": "<reasoning>", "content": "<final answer>"}]}
```

```
python - <pool>/guided/train_qwen.jsonl <staged>/train.jsonl <<'PY'
import json, sys
src, out = sys.argv[1:3]
with open(out, "w") as f:
    for line in open(src):
        if line.strip():
            f.write(json.dumps({"messages": json.loads(line)["messages"]}, ensure_ascii=False) + "\n")
PY
```

`convert_messages_low(messages, tokenizer)` renders a row with the model's chat template at low
reasoning effort and returns `{"input_ids", "loss_mask"}`. The mask is 0 over the prompt and 1 over
the assistant's output: reasoning, final answer and the closing `<|im_end|>`. The converter raises
if the template does not reproduce the prompt as an exact prefix; such a row is rejected.

For the hacking suite a row is one multi-turn conversation with tool calls. The converter is
`convert_game_low` in `../../hacking/distill/qwen38_agentic.py`; the loss covers every assistant
turn. The other settings are the same.

## From checkpoint to model

A fit writes `torch_dist` checkpoints that hold the base weights and the adapter. The step-200
checkpoint is the model.

```
git clone https://github.com/radixark/miles
git -C miles checkout 46847f29378f2e3ff4f29898bddcee35a1f67b8d
export PYTHONPATH=$PWD/miles L2W_TORCH_DIST_TOOLS=$PWD/miles/tools

python convert_torch_dist_lora_to_hf.py --input-dir <run>/checkpoints/iter_0000200 \
    --output-dir <merged model dir> --origin-hf-dir <Qwen3.8-27B full-precision weights> --force
python check_lora_fold.py <Qwen3.8-27B full-precision weights> <merged model dir>
```

`convert_torch_dist_lora_to_hf.py` computes `W + (alpha / rank) · B·A` in fp32 for every adapted
linear layer, drops the adapter tensors and writes safetensors shards plus `LORA_FOLD.json` (number
of folded modules and the largest weight change). It imports two things from the open-source `miles`
project: the module `tools/convert_torch_dist_to_hf.py` (found through `L2W_TORCH_DIST_TOOLS`) and
the function `load_hf_config`. It must run in the environment the checkpoint was trained in.

The merged model is served like the base model and evaluated with the CORE runner without insights
(`../../core`).
