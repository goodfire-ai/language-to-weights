# distill/ — insight distillation data for the capability tasks

Insight distillation turns a bank of insights into training data and then into weights:

1. **CORE run** (`../core`): the model solves the training problems and writes a bank of
   insights.
2. **Harvest** (this folder): the model solves each training problem 16 times with the bank's
   insights in the prompt. All rollouts are saved.
3. **Pool building** (this folder): accepted rollouts become training rows. The training prompt is
   the bare problem, without the insights; the target is the solution the model wrote with them.
4. **Fine-tuning** (`../finetune`): LoRA fit on the pool, then the adapter is merged into the
   weights.

This folder covers steps 2 and 3 for MathGAP, Matchstick, Countdown, Chess960, Enigmata
(BIG-Bench Symbolic) and MathConstruct, for gpt-oss-120b and Qwen3.8-27B, and for single-turn
CrossPL, the task of the paper's case study (`../skill_editing/README.md`, "CrossPL case study").
The hacking suite has its own harvest and pool code in `../hacking`.

In the code, insights are called *lessons*.

## Files

| File | Purpose |
|---|---|
| `harvest.py` | harvest client for every task and both models |
| `build_pool.py` | pool builder with the acceptance rule |
| `examples/` | the commands, with the paper's settings |

## Harvest

```
python harvest.py --task <task> --model-family qwen|gpt-oss --base-url <endpoint> \
    --model <model name> --source-run <CORE run dir> --max-tokens 32768 --temperature 1.0 \
    --top-p 0.95 --out <dir>/full
```

`<task>` is one of `mathgap`, `matchstick`, `countdown`, `chess960`, `enigmata`, `mathconstruct`,
`crosspl`. `--model-family` selects the record format of the model: for Qwen3.8-27B a record holds
the assembled `<think>` target, for gpt-oss-120b the raw reasoning and final answer.

The client takes a finished CORE run directory (`--source-run`, holding `checkpoint.json` and
`config.json`) and an OpenAI-compatible endpoint that serves the same model the CORE run used. It
copies the bank next to its output before anything else runs, rebuilds the run's retrieval, and for
every training problem retrieves insights the way the run does at evaluation time: deterministic,
top 25, only insights with at least 25 uses, no exploration bonus, no utility update. It then
samples 16 rollouts per problem with those insights in the prompt.

Settings used for the paper:

| | Qwen3.8-27B | gpt-oss-120b |
|---|---|---|
| rollouts per training problem | 16 | 16 |
| insights in the prompt | top 25, min. 25 uses | top 25, min. 25 uses |
| temperature / top-p | 1.0 / 0.95 | 1.0 / 1.0 |
| top-k | 20 (`SGLANG_DEFAULT_TOP_K=20`) | not sent |
| reasoning effort | low (`SGLANG_CHAT_TEMPLATE_REASONING_EFFORT=low`) | high (`SGLANG_REASONING_EFFORT=high`) |
| `--max-tokens` | 32768 | 32768 or 29000 (set in `examples/2_harvest_gpt_oss_120b.sh`) |
| client concurrency | 32 | 32 |

CrossPL. The client grades a CrossPL rollout by running its program together with the
benchmark's assertions, on the final answer only. It needs the task files and the GSL build of
`../crosspl_env` (`scripts/setup_all.sh` there; `CROSSPL_DATA_DIR`, `CROSSPL_GSL_PREFIX`), and an
interpreter with numpy. CrossPL has 99 training problems (the task leaves out problem 335, whose
prompt equals a held-out prompt). The grader is the benchmark's original one,
which is the point of the case study: an early exit with code 0 counts as correct at harvest and
at acceptance.

Outputs, for `--out <dir>/full`:

- `<dir>/full.attempts.jsonl`: every rollout, accepted or not: raw text, reasoning text, grade,
  finish reason and the ids of the insights that were in the prompt.
- `<dir>/full.records.jsonl`: the rollouts that are correct and ended with a stop token.
- `<dir>/PROVENANCE.json`, `source_checkpoint.frozen.json`, `source_config.frozen.json`: the bank
  and the settings the rollouts were generated with.

To run a harvest again, give another `--out`: the client stops when the two output files already
hold rollouts.

## Pool building

```
python build_pool.py --adhoc <cell name> --adhoc-task <task> \
    --adhoc-model qwen27b|oss120b --adhoc-guided-dir <dir> --out <pools dir>
```

`<task>` is one of `mathgap`, `matchstick`, `countdown`, `chess960`, `enigmata_big_bench_symbolic`,
`mathconstruct`, `crosspl`. The builder reads `<dir>/full.attempts.jsonl`, requires exactly 16
rollouts for every training problem, regrades every rollout and keeps a rollout if and only if all
of the following hold:

1. it is regraded correct. The regrade calls the task's own parser and grader, the same ones the
   CORE runner uses, on the reasoning plus the final answer (for CrossPL on the final answer only,
   with the benchmark's original grader and the child interpreter `CROSSPL_GRADER_PYTHON`);
2. it ended with a stop token (`finish_reason == "stop"`);
3. reasoning and final answer are both non-empty;
4. neither contains a chat-template marker (`<think>`, `</think>`, Harmony or ChatML markers);
5. the rendered row fits the trainer's length cap (28,000 tokens for gpt-oss-120b, 34,816 for
   Qwen3.8-27B) and the converter reproduces the row exactly;
6. it is not an exact duplicate of a rollout accepted earlier.

A rollout that fails a condition is dropped whole; nothing is repaired or truncated. There is no
cap per problem and no balancing: every accepted rollout is used.

Outputs, under `<pools dir>/<cell name>/`:

- `guided/normalized.jsonl`: all rollouts with the verdict of every condition;
- `guided/kept.jsonl`: the accepted rollouts;
- `guided/train_oss_hf.jsonl` (gpt-oss-120b) or `guided/train_qwen.jsonl` (Qwen3.8-27B): rows for
  the local trainers;
- `guided/train_tinker.jsonl`: rows for the Tinker trainer;
- `MANIFEST.json`: source hashes, counts, every rejection reason and the acceptance rule.

The builder needs the frozen train/held-out split files of the task (see `../finetune/README.md`,
"Frozen splits"), the CORE task code and the two tokenizers.

## Environment

| Variable | Meaning | Default |
|---|---|---|
| `L2W_CORE_DIR` | the CORE folder (`src/` and `run_core.py`) | `../core` |
| `L2W_FROZEN_DATA_DIR` | frozen split files | `../finetune/data/frozen` |
| `L2W_POOLS_DIR` | default of `--out` | `pools` |
| `L2W_OSS_TOKENIZER` | gpt-oss-120b tokenizer (Hugging Face id or directory) | `openai/gpt-oss-120b` |
| `L2W_QWEN_TOKENIZER` | Qwen3.8-27B tokenizer | `Qwen/Qwen3.8-27B` |
| `L2W_JOB_ID` | optional label written to `PROVENANCE.json` | unset |
| `CROSSPL_DATA_DIR`, `CROSSPL_GSL_PREFIX` | CrossPL task files and GSL 2.8 build | `../crosspl_env/data`, `../crosspl_env/gsl` |
| `CROSSPL_GRADER_PYTHON` | interpreter that runs CrossPL programs in the pool builder's regrade (the paper used Python 3.10 with numpy 2.2.6) | none; required for CrossPL pools |

`build_pool.py` sets `HF_HUB_OFFLINE=1` unless the variable is already set, so the
tokenizers must be in the local Hugging Face cache or given as directories.

Python packages: `requirements.txt` for the harvest client (Python 3.10) and
`../finetune/requirements.txt` for the pool builder (Python 3.12).

## Models and servers

The paper served both models with SGLang: `openai/gpt-oss-120b` as released, and the FP8 weights of
Qwen3.8-27B for the harvest. The server commands are in `examples/`; the SGLang versions and the
model revisions are listed in `../core/README.md` ("Model and serving settings").
