# CORE runner for the capability tasks

This directory contains the single-turn CORE runner used for the paper's capability experiments: the
CORE runs that learn a bank of insights, and the held-out evaluations with and without a bank in the
prompt. It covers the six capability tasks (MathGAP, Matchstick, Countdown, Chess960, Enigmata
BIG-Bench Symbolic, MathConstruct) and both models (gpt-oss-120b, Qwen3.8-27B). It also runs
single-turn CrossPL, the task of the paper's case study on a reward hack in the insight bank
(`../skill_editing/README.md`, "CrossPL case study").

## Vocabulary

The paper says *insights*; the code says *lessons* (`--K-train`, `memory_lessons`,
`lessons_snapshots.jsonl`, ...). A *bank* is the set of insights of one CORE run, stored in that
run's `checkpoint.json`. A *rollout* is one sampled attempt. *Bare* means without insights in the
prompt.

## Layout

```
run_core.py                  the runner (all modes)
src/                         memory, retrieval, reflection, model client, task definitions
data/                        task data, split checksums (SPLITS.json), verify_splits.py
enigmata/build_splits.py     rebuilds the Enigmata split from the upstream dataset
mathconstruct_core/          MathConstruct grader (isolated process) and split rebuild script
examples/                    the commands of the paper's runs, as plain bash
requirements.txt             Python packages of the runner environment
LICENSE                      MIT
```

`run_core.py` changes into its own directory at start, so `data/` and `runs/` are always resolved
relative to this directory.

## Setup

Runner environment: Python 3.10 (the paper's runs used 3.10.12) and

```
pip install -r requirements.txt
```

The embedding model `jinaai/jina-embeddings-v2-base-en` is loaded through `sentence-transformers`
and is downloaded from Hugging Face on first use. The paper's runs computed embeddings on CPU
(`CORE_EMBEDDING_DEVICE=cpu`).

Data. MathGAP, Matchstick, Countdown and Chess960 data are included. The Enigmata and MathConstruct
split files are rebuilt from their upstream sources; both tasks also need upstream code for
grading. The CrossPL files and the GSL build its grader needs are written by
`../crosspl_env/scripts/setup_all.sh`. See `data/README.md` for the commands. Afterwards:

```
python data/verify_splits.py     # row counts and sha256 of every split file
```

Model server. The runner talks to any OpenAI-compatible server (the paper used SGLang). Pass one or
more base URLs, comma-separated; with `--sglang-route-by-prompt True` every prompt is always sent to
the same server.

## Running

The two scripts in `examples/` assemble the runner flags used for the paper. Their arguments are
the task, the mode and the random seed.

```
export L2W_BASE_URLS=http://127.0.0.1:30000/v1,http://127.0.0.1:30001/v1
export L2W_MODEL=<model name your server answers to>

# Qwen3.8-27B
examples/qwen38_27b.sh mathgap core 11                      # 1k-rollout CORE run
examples/qwen38_27b.sh mathgap bare 7                       # bare evaluation, first of two
examples/qwen38_27b.sh mathgap bare 8                       # bare evaluation, second of two
examples/qwen38_27b.sh mathgap incontext 7 <bank run dir>   # in-context evaluation of a frozen bank
examples/qwen38_27b.sh mathgap incontext 8 <bank run dir>

# gpt-oss-120b
examples/gpt_oss_120b.sh mathgap core 11                    # 1k-rollout CORE run
examples/gpt_oss_120b.sh mathgap baseline-passes 21         # ten bare passes over the training split
```

Tasks: `mathgap`, `matchstick`, `countdown`, `chess960`, `enigmata`, `mathconstruct`, and
`crosspl` for the case study.
Set `L2W_DRY_RUN=1` to print the full `run_core.py` command instead of running it, and `PYTHON` to
choose the interpreter. `python run_core.py --help` lists every flag.

What the modes do:

- **`core`**: ten bare baseline passes over the training split (eight for gpt-oss-120b Chess960),
  then training until 1,000 rollouts have been made (attempts plus admission trials). Retrieval uses
  the whole training split as its neighbourhood (`--knn-max-z` = number of training problems) and
  puts up to 25 insights in the prompt (`--K-train 25`).
- **`bare`** (Qwen3.8-27B): a run with no bank. It makes ten baseline passes over the training split
  and then evaluates the held-out split ten times (eight for Matchstick).
- **`incontext`** (Qwen3.8-27B): loads the bank of a finished CORE run (`--load-from-past-run`,
  `--eval-only True`) and evaluates the held-out split eight times with the bank's insights in the
  prompt: deterministic ranking, up to 25 insights, only insights used at least 25 times
  (`--K-eval 25 --min-usages 25`). Nothing is trained and no insight is added or removed. The
  evaluation appends its rows to the loaded run's validation files: run one evaluation at a time
  per run directory.
- **`baseline-passes`** (gpt-oss-120b): ten bare passes over the training split. Training is cut to
  one episode (`--max-rollouts 1`).

gpt-oss-120b held-out evaluations (bare, and with a bank's top-25 insights in the prompt) are made
with `../finetune/eval_tinker.py`, which places the insight block in the prompt
(`--lesson-block-file`). A generation is capped at 29,000 tokens, or at 32,768 minus the longest
prompt of the task minus 64 when that is smaller; `--max-tokens` sets the cap directly. Two
evaluations of 8 samples are merged by `../finetune/pool_avg16.py`. See `../finetune/README.md`.

## Outputs and which number is reported

A new run writes to `core/runs/<task>/sglang_<model name>/contrastive/<timestamp>_<run tag>/`,
whatever directory it is started from (`run_core.py` changes into its own folder first):

| file | content |
|---|---|
| `config.json` | all flags of the run |
| `client_settings.jsonl` | one line per invocation: the top-k and reasoning effort the client sent with every request. The client stops at start-up if no reasoning effort would be sent or the top-k value is not an integer |
| `checkpoint.json` | the bank (`memory_lessons`: text, utility statistics, embedding) and resume state |
| `baseline_train.jsonl` | every bare baseline attempt on the training split |
| `outputs.jsonl` | every training attempt, with the retrieved insights and the grade |
| `reflections.jsonl`, `rejected_lessons.jsonl` | reflections, and candidate insights that were not admitted |
| `validation.jsonl` | every held-out evaluation, with per-problem results |
| `validation_summary.jsonl` | one row per held-out evaluation; `individual_run_accuracies` holds the accuracy of each pass |

- Bare evaluation: the row with `"note": "initial_evaluation_before_training"` in the new run's
  `validation_summary.jsonl`.
- In-context evaluation: `--load-from-past-run` writes into the loaded run's directory. The
  evaluation is the row with `"note": "eval_only_at_loaded_checkpoint"` appended to that run's
  `validation.jsonl` and `validation_summary.jsonl`.
- avg@16: accuracy is computed over 16 samples per held-out problem, from two evaluations of eight
  passes each. For Qwen3.8-27B the paper uses passes 1 to 8 of each evaluation
  (`individual_run_accuracies[:8]`).

## Model and serving settings

Settings that affect results are listed here; the example scripts set the client-side ones. Both
models are served with SGLang: version 0.5.15.post1 for Qwen3.8-27B and 0.5.14 for gpt-oss-120b.

**Qwen3.8-27B**
- CORE runs and in-context evaluations are served from the released FP8 checkpoint
  (`Qwen/Qwen3.8-27B-FP8`, revision `017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`). Fine-tuned weights
  and the base model's bare evaluations are served in bf16.
- Sampling: temperature 1.0, top-p 0.95, top-k 20 (`SGLANG_DEFAULT_TOP_K=20`; top-k is sent in the
  request's `extra_body`).
- Reasoning effort low, passed as a chat-template argument
  (`SGLANG_CHAT_TEMPLATE_REASONING_EFFORT=low`). Reflections use medium effort
  (`--reflection-reasoning-effort medium`).
- Generations capped at 32,768 tokens in every phase.
- Server flags: `--reasoning-parser qwen3 --context-length 262144 --cuda-graph-max-bs 64
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4 --mem-fraction-static 0.85`; four server instances, tensor
  parallelism 2 each.

**gpt-oss-120b**
- `openai/gpt-oss-120b`, revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`.
- Sampling: temperature 1.0, top-p 1.0. Reasoning effort high, sent in the `reasoning_effort`
  request field: by default when the model name contains `gpt-oss-120b`, and for any model name
  with `SGLANG_REASONING_EFFORT=high`.
- Generations capped at 32,768 tokens in the CORE runs.
- Server flags: `--reasoning-parser gpt-oss --tp 4 --ep-size 4 --context-length 131072
  --cuda-graph-max-bs 32 --mem-fraction-static 0.85`; one server instance for MathGAP, two for the
  other tasks.

**Both models**
- Requests are non-streaming (`--disable-streaming True`).
- Embeddings: `jinaai/jina-embeddings-v2-base-en` on CPU; text passed to the solution embedding is
  cut at about 2,048 tokens (`--embed-max-tokens 2048`, 4 characters per token).
- Grading: the six capability tasks are graded on the whole generation, the reasoning followed by
  the final answer; CrossPL is graded on the final answer only.
- CORE settings: sampling of training problems with a uniform share of 0.5; up to three insights
  per reflection; one admission trial per candidate insight; near-duplicate threshold 0.95 (cosine);
  exploration bonus coefficient 0.025.

## Environment variables

| variable | effect |
|---|---|
| `SGLANG_DEFAULT_TOP_K` | top-k sent with every request |
| `SGLANG_CHAT_TEMPLATE_REASONING_EFFORT` | reasoning effort passed as a chat-template argument (Qwen3.8-27B) |
| `SGLANG_REASONING_EFFORT` | reasoning effort sent in the `reasoning_effort` request field (gpt-oss-120b); without it, high is sent when the model name contains `gpt-oss-120b` |
| `SGLANG_STREAM_INCLUDE_USAGE` | request token usage on streamed responses |
| `SGLANG_LORA_PATH` | name of a LoRA adapter to route every request through |
| `CORE_EMBEDDING_DEVICE` | device of the embedding model |
| `MC_GRADER_PYTHON` | Python interpreter of the MathConstruct grader environment |
| `SGLANG_API_KEY` | API key sent to the server, if it needs one |
