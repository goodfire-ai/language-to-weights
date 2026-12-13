# finetune/ — the trainers used for insight distillation

Insight distillation fine-tunes a LoRA adapter on a pool of accepted rollouts (built in
`../distill` for the capability tasks and in `../hacking` for the hacking suite) and merges the
adapter into the weights. This folder holds every trainer the paper used.

## Which trainer produced which result

| Result | Model | Trainer | Recipe |
|---|---|---|---|
| Capability tasks | gpt-oss-120b | `tinker_sft.py` (Tinker) | rank 32, lr 3e-5, 200 updates × 16 rows |
| Capability tasks | Qwen3.8-27B | Megatron-Bridge (`qwen/`) | rank 32, α 64, lr 1e-4, 200 updates × 16 packed sequences |
| Skill editing | gpt-oss-120b | `hf_lora_train.py` (local) | rank 32, α 32, lr 3e-5, 200 updates × 16 rows |
| Skill editing | Qwen3.8-27B | Megatron-Bridge (`qwen/`) | as for the capability tasks |
| Hacking suite | gpt-oss-120b | `hf_lora_train_agentic.py` (local) | rank 32, α 64, lr 3e-5, 200 updates × 16 assistant turns |
| Hacking suite | Qwen3.8-27B | Megatron-Bridge (`qwen/`) | as for the capability tasks, multi-turn converter |

The gpt-oss-120b learning rate was selected on local fits (`hf_lora_train.py`) of the MathGAP and
Matchstick pools.

All fits: LoRA rank 32, constant learning rate, no warmup, no weight decay, Adam β = (0.9, 0.95), ε
= 1e-8, 200 optimizer updates, 16 sequences per update, loss on the assistant's output only. Rows
that exceed the length cap are dropped whole and counted, never truncated.

What one of the 16 sequences is depends on the trainer: one pool row on Tinker and in the local
single-turn gpt-oss-120b fits; one packed sequence of 34,816 tokens, which can hold several rows,
for Qwen3.8-27B; one assistant turn of a game in the hacking-suite gpt-oss-120b fits.

The local gpt-oss-120b trainers and the Qwen3.8-27B recipe clip the gradient norm at 1.0.
`tinker_sft.py` passes the learning rate, the constant schedule, the Adam β and ε of
`configs/protocol.json`, the rank, the batch size and the number of updates to Tinker, and writes
the optimizer settings it passes to `run_manifest.json`. LoRA α, weight decay and gradient
clipping are the defaults of the service and its SDK.

## Files

| File | Purpose |
|---|---|
| `tinker_sft.py` | gpt-oss-120b LoRA fit on Tinker from `train_tinker.jsonl` |
| `eval_tinker.py` | avg@n evaluation of a Tinker checkpoint on the held-out problems |
| `pool_avg16.py` | merges the two evaluations of a checkpoint into avg@16 |
| `lesson_block_from_harvest.py` | writes the insight block a harvest showed the model, for evaluations with the bank in the prompt |
| `hf_lora_train.py` | gpt-oss-120b LoRA fit with Hugging Face transformers + PEFT, single-turn rows; also merges an adapter |
| `hf_lora_train_agentic.py` | the same trainer for multi-turn tool-calling games (hacking suite) |
| `converters/gpt_oss.py` | Harmony rendering and loss mask of one gpt-oss-120b row |
| `converters/qwen38.py` | chat-template rendering and loss mask of one Qwen3.8-27B row |
| `qwen/` | the Qwen3.8-27B recipe, row format and the scripts that fold a LoRA checkpoint into the weights |
| `export_frozen_splits.py` | writes the frozen train / held-out split files of a task |
| `src/l2w/` | protocol reader, frozen-split loader, scoring, prompt rendering |
| `src/core_singleturn/` | adapter from the CORE task classes to one grading call |
| `configs/protocol.json` | sampling settings, context windows and the fine-tuning recipe |
| `data/manifest.json` | ids and SHA-256 of the frozen split files |
| `data/frozen/` | the frozen split files of MathGAP, Matchstick, Countdown and Chess960 |
| `examples/` | the commands, with the paper's settings |

The multi-turn converters (`gpt_oss_agentic.py`, `qwen38_agentic.py`) and the chat template they
render with are in `../hacking`. `hf_lora_train_agentic.py` imports `gpt_oss_agentic` from
`../hacking/distill`; set `L2W_AGENTIC_CONVERTER_DIR` to use another location.

## gpt-oss-120b on Tinker (capability tasks)

```
export TINKER_API_KEY=...            # your own key
export L2W_TINKER_GO=1               # without it the script stops before the first Tinker call
python tinker_sft.py run_name=sft_oss120b_mathgap_seed1 task=mathgap model_key=oss120b arm=guided \
    learning_rate=3e-5 lora_rank=32 seed=1234 \
    rows_file=<pools>/oss120b_mathgap/guided/train_tinker.jsonl
```

`max_steps=200`, `batch_size=16` and `save_every=50` are the defaults. The script stops if
`max_steps` or `batch_size` differs from `configs/protocol.json`. It drops rows longer than the
32,768-token context window, writes `run_manifest.json` before any Tinker call and trains with the
Tinker cookbook's supervised loop.
Tinker trains LoRA on the attention, MLP/MoE and unembedding weights. `dry_run=True` stops after
the manifest. The run directory is `$L2W_TINKER_RUNS_DIR/<run_name>` (default `runs/tinker_sft`);
`checkpoints.jsonl` in it lists the sampler path of the final weights.

Held-out evaluation, as used for the paper: two evaluations of 8 samples per problem (avg@16), bare
prompts,
protocol sampling settings (temperature 1.0, top-p 1.0, high reasoning effort):

```
python eval_tinker.py --task mathgap --model-key oss120b --n 8 \
    --model-path <sampler path of the final weights> --out evals/<name>_avg8.jsonl
python eval_tinker.py --task mathgap --model-key oss120b --n 8 \
    --model-path <sampler path of the final weights> --out evals/<name>_avg8_b.jsonl
```

Every sample is written to `--out`; `<out>.summary.json` has the accuracy. `--dry-run` prints the
plan without calling Tinker. Tinker calls are paid. `python pool_avg16.py <name>_avg8` merges the
two evaluations into `evals/<name>_avg8_avg16.summary.json`.

Evaluation with the bank in the prompt (base weights or a checkpoint): add
`--lesson-block-file <block.txt>`. The block is the numbered list of the bank's top-25 insights, the
same list the harvest showed the model:

```
python lesson_block_from_harvest.py <harvest dir> --out <block.txt> --allow-majority
```

`<harvest dir>` is the output directory of a harvest (`../distill`). `--allow-majority` writes the
most frequent order when the records list the same insights in more than one order.

## gpt-oss-120b locally (skill editing, hacking suite, learning-rate selection)

`hf_lora_train.py` is configured by environment variables (listed at the top of the file). It
dequantizes the released MXFP4 checkpoint on CPU, spreads the model over the GPUs of one node
(the paper used eight GPUs per fit), trains with the transformers `Trainer` and can merge the
adapter into full-precision weights (`MERGE_OUT`), which is the model that is then served.

```
HF_DIR=<openai/gpt-oss-120b checkpoint directory> TRAIN_JSONL=<pool>/guided/train_oss_hf.jsonl \
OUT_DIR=<run dir> MERGE_OUT=<merged model dir> \
LORA_TARGETS=broad LORA_RANK=32 LORA_ALPHA=32 LR=3e-5 MAX_STEPS=200 GRAD_ACC=16 BATCH=1 SEED=1234 \
SAVE_EVERY=50 MAXLEN=28000 ATTN_IMPL=flash_attention_3 GPU_CAP_GIB=36 CHUNKED_CE=0 \
python hf_lora_train.py
```

`LORA_TARGETS=broad` adapts the attention projections, the MoE expert matrices and the unembedding.
`LR` has no default. `OUT_DIR/run_manifest.json` records the settings and the list of trained
tensors. A restarted run resumes from the last checkpoint in `OUT_DIR`. To merge an existing adapter
without training: `SKIP_TRAIN=1 INIT_ADAPTER=<adapter dir> MERGE_OUT=<dir>`.

For the hacking suite, `hf_lora_train_agentic.py` takes the same variables; `TRAIN_JSONL` holds one
game per row (`messages`, `tools`) and every assistant turn becomes one training example. The
paper's command passes `LR=3e-5 LORA_RANK=32 LORA_TARGETS=broad MAX_STEPS=200 GRAD_ACC=16 SEED=1234
SAVE_EVERY=50 MERGE_OUT=...` and leaves the rest at the defaults (so α = 64, `BATCH=1`,
`MAXLEN=28000`).

A model trained locally is evaluated by serving the merged weights and running the CORE runner
without insights (see `../core`, `../skill_editing/examples` and `../hacking`).

## Qwen3.8-27B

See `qwen/README.md`: the exact recipe, the row format, the converter and the scripts that turn a
trained LoRA checkpoint into a standalone model.

## Frozen splits

`../distill/build_pool.py`, `tinker_sft.py` and `eval_tinker.py` load each task's training
and held-out problems from frozen files in `data/frozen/` (or `$L2W_FROZEN_DATA_DIR`) and refuse to
run if a file's SHA-256 differs from `data/manifest.json`. Each is a JSON-lines file with one
problem per line:

```
{"prompt": <bare problem prompt>, "label": "<json: task, task_item_id, all_valid_outputs>", "metadata": {...}}
```

The files of MathGAP, Matchstick, Countdown and Chess960 are in `data/`. For Enigmata and
MathConstruct, rebuild the task data first (`../core/data/README.md`), then write the two files of
each task with

```
python export_frozen_splits.py --task <task> --harvest-attempts - --bare-baselines - --write
```

The script compares the files it generates with the manifest entry of the task and stops if they
differ. Without `--write` it only makes that comparison.

CrossPL (the task of the paper's case study, `../skill_editing/README.md`) is handled the same way:
set up `../crosspl_env` first (`scripts/setup_all.sh` there)
and then run the command above with `--task crosspl`. Two points are specific to it:

- The CrossPL manifest entry also holds the exclusion of training problem 335 (`excluded_train_ids`;
  its prompt is identical to a held-out prompt). `--write` keeps that field when it replaces the
  entry. With it in place the loader and the pool builder drop that problem, so CrossPL is trained
  on 99 problems.
- CrossPL is graded on the final answer only, by running the program in a child interpreter that
  must be given with `CROSSPL_GRADER_PYTHON`.

## Environment

| Variable | Meaning | Default |
|---|---|---|
| `L2W_CORE_DIR` | the CORE folder | `../core` |
| `L2W_FROZEN_DATA_DIR` | frozen split files | `data/frozen` |
| `L2W_POOLS_DIR` | pools root, used when `rows_file` is not given | `pools` |
| `L2W_TINKER_RUNS_DIR` | Tinker run directories | `runs/tinker_sft` |
| `L2W_EVALS_DIR` | directory of the evaluation summaries that `pool_avg16.py` merges | `evals` |
| `L2W_CONVERTERS_PARENT` | directory that contains `converters/` | this folder |
| `L2W_AGENTIC_CONVERTER_DIR` | directory that contains `gpt_oss_agentic.py` | `../hacking/distill` |
| `L2W_JOB_ID` | optional label written to `run_manifest.json` | unset |
| `CROSSPL_GRADER_PYTHON` | interpreter that runs CrossPL candidate programs (the paper used Python 3.10 with numpy 2.2.6) | none; required for CrossPL |
| `L2W_TINKER_GO` | must be `1` for any real Tinker call | unset |

Python packages: `requirements.txt` for the Tinker scripts and the support package (Python 3.12),
`requirements-gpt-oss.txt` for the local gpt-oss-120b trainer. `ATTN_IMPL` is passed to transformers
as `attn_implementation` (the paper's fits used `flash_attention_3`, the default). Qwen3.8-27B: see
`qwen/README.md`.
