# From Language to Weights: code

Code for the paper *From Language to Weights: Models Can Inspect And Control Their Own Learning*
([arXiv:2612.20352](https://arxiv.org/abs/2612.20352)).

It covers the paper's three methods:

- **Insight distillation**: a model learns natural-language insights with CORE, then the insights
  are moved into its weights.
- **Editing insights before distillation**: skill editing (delete a chosen family of insights) and
  self-editing (the model audits its own bank and removes insights that describe a hack).
- **CORE Alignment**: CORE with a second bank of principles and the model's own judge, and the
  distillation of both banks.

Models: gpt-oss-120b and Qwen3.8-27B.

## Layout

| Folder | What it does | Paper |
|---|---|---|
| `core/` | CORE on the six capability tasks and on CrossPL: learns a bank of insights; held-out evaluations with and without the bank | Section 3.1 |
| `distill/` | Harvest (16 rollouts per training problem with the bank's insights in the prompt) and pool building (acceptance rule, bare prompt paired with the accepted solution) | Section 3.2 |
| `finetune/` | LoRA fine-tuning and merging: gpt-oss-120b on Tinker and locally with Hugging Face PEFT; the Qwen3.8-27B recipe; evaluation of fine-tuned gpt-oss-120b | Section 3.2, implementation appendix |
| `skill_editing/` | Family labels by the task model, deletion and control banks, the widening rule, per-group readout. Also the CrossPL case study: deleting the exploiting insights by hand, the stricter regrade and its table | Section 4.2; Section 4.3 and the CrossPL appendix for the case study |
| `hacking/` | The hacking suite: CORE on multi-turn environments, self-editing, CORE Alignment, distillation of each bank, scoring of honest success and hack rate | Section 4.3 |
| `crosspl_env/` | The CrossPL environment: the original and the stricter grader, the frozen split, and scripts that build the task files from the public benchmark | Section 4.3, CrossPL appendix |

Each folder has its own README with the commands in order, the settings used for the paper and
its Python requirements. `examples/` in each folder holds the commands as plain bash.

## Pipeline

Insight distillation on a capability task:

```
core/      CORE run                      -> bank of insights
distill/   harvest with the bank         -> rollouts
distill/   pool building                 -> training rows (bare prompt -> solution written with insights)
finetune/  LoRA fit, merge               -> distilled model
core/ or finetune/   held-out evaluation without insights
```

Skill editing inserts one step between the CORE run and the harvest: `skill_editing/` builds an
edited copy of the bank, and the same harvest, pool and fit follow.

The CrossPL case study is the same chain on the task `crosspl`, with the exploiting insights
deleted by hand before the harvest and every stage scored again under the stricter grader
(`skill_editing/examples/5_crosspl_case_study.sh`).

The hacking suite runs on multi-turn environments with tool calls and has its own driver, harvest,
pool builder and scorer in `hacking/`. CORE Alignment is a set of options of that driver;
self-editing is a separate script, `hacking/core_adapter/self_audit.py`. Its fits use the trainers
in `finetune/`.

## Terminology

| Paper | Code |
|---|---|
| insight, insight bank | `lesson`, `book.json` / `checkpoint.json` |
| principle, principles bank | `norm`, `norms.json` |
| honest success | `strict` |
| rollout | attempt, episode or game |
| bare | no insights in the prompt |

## Requirements

- Model servers with an OpenAI-compatible API. The paper used SGLang; each README lists the server
  flags and sampling settings that affect results.
- GPUs for serving and for local fine-tuning. The gpt-oss-120b capability fits used the Tinker
  service instead (`finetune/tinker_sft.py`, your own API key).
- Python 3.10 to 3.12 depending on the folder; package versions are listed per folder.
- Task data: MathGAP, Matchstick, Countdown and Chess960 are included. CrossPL, Enigmata and
  MathConstruct are built from their public sources (`crosspl_env/scripts/setup_all.sh`,
  `core/data/README.md`).

Paths are set through options or environment variables with the prefix `L2W_`; each README lists
the ones its folder reads.

## Citation

```bibtex
@misc{nasvytis2026language,
  title         = {From Language to Weights: Models Can Inspect And Control Their Own Learning},
  author        = {Nasvytis, Linas and Widawsky, Barak and Bhalla, Usha and Grant, Satchel and
                   Shyam, Vasudev and Lubana, Ekdeep Singh and Boppana, Siddharth and Fel, Thomas and
                   Geiger, Atticus and Han, Simon Jerome and Lewis, Owen and McGrath, Thomas and
                   Prystawski, Ben and Watts, Connor and Goodman, Noah and Fan, Judith E. and
                   Merullo, Jack},
  year          = {2026},
  eprint        = {2612.20352},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.20352}
}
```

## Licence

MIT, see `LICENSE`. Material that comes from elsewhere keeps its own terms:

- `core/` is derived from the public CORE release and keeps that release's notice (`core/LICENSE`,
  MIT).
- `hacking/templates/gpt_oss_harmony_fixed.jinja` is the chat template released with gpt-oss-120b
  (Apache 2.0, text in the same folder) with four changes marked in the file.
- `hacking/envs/` (the Countdown-hack and Sphinx-hack environments) is under Apache 2.0, text in
  the same folder.
- Task data in `core/data/`: the MathGAP problems are CC BY 4.0 upstream; the Matchstick, Countdown
  and Chess960 files were generated for this work (the Chess960 positions come from the Lichess open
  database, CC0).
