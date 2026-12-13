# Skill editing

Code for the paper's skill-editing experiment (Section 4.2, "Editing insights controls what skills
are learned", and the appendix section "Selective Skill Editing").

The experiment asks whether choosing which insights are distilled controls which skills end up in
the weights. For one bank of 25 insights, three models are distilled and compared on two groups of
held-out problems:

| model | bank the model reads while it generates its training solutions |
|---|---|
| full | all 25 insights (ordinary insight distillation) |
| deleted | the bank without one family of insights, e.g. every insight about chain equalities; nothing is added back |
| retained | the control: the targeted family is kept and other insights are removed |

Vocabulary: the paper says *insights*, the code says `lessons`. A *bank* is the set of insights of
one CORE run. *Bare* means evaluated without insights in the prompt. A *rollout* is one model
attempt at one problem.

## Tasks, families, problem groups

| task | targeted family (letter) | held-out group that needs it | other group |
|---|---|---|---|
| Matchstick | chain equality (C): an equation may contain a second `=` | `chain`: every valid answer has two or more `=` (20 problems) | other puzzles (80) |
| MathGAP | transfers (T): apply "X gives N to Y" as sequential updates | `gives`: the problem states a transfer (70) | other problems (30) |
| Chess960 | mate search (M): look for checkmate first | `mate1`: mate-in-one puzzles (35) | other positions (65) |

- The written definition of every family is in `judge_families.py` (`RULES`). The task model sees
  all families of its task and an `other` category; only the targeted family is edited.
- The problem groups are computed from the split files in `groups.py` (held-out) and in
  `train_screen.py` (training split, same properties). Group sizes above are those of the paper's
  held-out splits.

## Protocol

Inputs, from the ordinary pipeline: a finished CORE run, its full-bank harvest, and the
model distilled from it (`../core`, `../distill`, `../finetune`).

1. **Dump the bank** (`rep_banks.py`): the 25 insights the harvest showed the model, in that order,
   with their use counts.
2. **Label** (`judge_rep_banks_self.py`): the task model itself (the model whose bank it is) reads
   the family definitions and the 25 insights and assigns each insight to one family or to `other`.
   Three votes; an insight gets the label that most of its votes give it, and ties go to `other`. A
   vote whose reply cannot be parsed, or that leaves the insight out, is not counted. No label is
   reviewed or changed by hand.
3. **First-pass edit** (`make_self_keep.py`): two keep-sets per bank.
   - `del<F>self_<bank>`: delete the targeted family. Deleted insights are not replaced.
   - `keep<F>self_<bank>`: retain the targeted family. MathGAP: keep the most-used family insights,
     as many as the deletion arm keeps (`min(|T|, 25-|T|)`). Matchstick and Chess960: keep the whole
     family and nothing else.
4. **Edited-bank run directories** (`make_edit_clone.py`): a copy of the CORE run whose bank holds
   exactly the kept insights, with their text, embeddings and statistics. Two checks must pass: the
   copy loads through the CORE loader, and retrieval returns exactly the kept insights on every
   held-out problem.
5. **Harvest from the edited bank** (first step of `examples/2_*.sh` / `examples/3_*.sh`).
6. **Widening rule** (`train_screen.py`, training split only): on the targeted group, compare pass
   rates of bare attempts, the full-bank harvest and the deletion harvest. If the deletion removes
   less than half of the full bank's train-side gain, `(full - deleted) / (full - bare) < 0.5`, the
   deletion is widened:
   - `judge_widen_self.py`: the task model is shown the family definition and the remaining insights
     and names every remaining insight that still prescribes, enables or hints at the skill (three
     votes; a position enters the set when it is named at least twice over the three replies).
   - `make_self_widen_keep.py`: `del<F>xself_<bank>` deletes the family plus that set;
     `keep<F>xself_<bank>` keeps the most-used insights of the deleted set, as many as the deletion
     leaves. These replace the first-pass arms of that bank. The rule applies only when the
     train-side gain is positive; `train_screen.py` prints the gain.

7. **Distil each arm** (`examples/2_distill_edited_bank_qwen.sh`,
   `examples/3_distill_edited_bank_gpt_oss_120b.sh`): harvest, gate, training pool, LoRA fit, two
   bare evaluations.
8. **Readout** (`readout.py`): per-group accuracy of the three models and paired differences to the
   full-bank model.

In the paper this is run on three banks per task and model.

## Files

| file | what it does |
|---|---|
| `judge_families.py` | family definitions (`RULES`), reply parser, Cohen's kappa |
| `groups.py` | held-out problem id -> group, per task |
| `rep_banks.py` | dump the 25 displayed insights of a bank |
| `judge_rep_banks_self.py` | family labels by the task model (votes, majority) |
| `make_self_keep.py` | keep-sets of the first-pass deletion and retained arms |
| `train_screen.py` | train-split pass rates per group and the widening rule |
| `judge_widen_self.py` | widening set by the task model |
| `make_self_widen_keep.py` | keep-sets of the widened deletion and its count-matched control |
| `make_edit_clone.py` | build and check an edited-bank run directory from a keep-set |
| `make_pruned_bank_run.py` | helpers used by `make_edit_clone.py` (checkpoint filtering, load and retrieval check) |
| `readout.py` | per-problem bare evaluations -> per-group accuracy and paired differences over banks |
| `examples/1_label_and_edit.sh` | steps 1-4 as plain commands |
| `examples/2_distill_edited_bank_qwen.sh` | steps 5 and 7 for Qwen3.8-27B |
| `examples/3_distill_edited_bank_gpt_oss_120b.sh` | steps 5 and 7 for gpt-oss-120b |
| `examples/4_screen_widen_readout.sh` | steps 6 and 8 |
| `crosspl_bank_edit.py` | CrossPL case study: delete insights from a bank (pattern or id list) and simulate retrieval before and after |
| `crosspl_scan.py` | CrossPL case study: early-exit scan and stricter re-grade of saved rollouts |
| `crosspl_table.py` | CrossPL case study: the appendix table from the scan summaries |
| `crosspl_regrade.py` | CrossPL: stricter re-grade of whole held-out evaluations |
| `examples/5_crosspl_case_study.sh` | the case study as plain commands |

The example scripts are plain bash with the commands and flags of each step; start the model
servers and the fine-tuning jobs separately.

## Names and locations

- A bank is named `<task>__<model>__<bank>` with task `matchstick | mathgap | chess960`, model
  `qwen27b | oss120b`, bank `s1 | rep2 | rep3`. Arm names end in the bank tag, with `s1` written
  `p1` (for example `delCself_p1`, `keepTxself_rep3`).
- `L2W_BANKS_DIR` (default `banks`): bank dumps. `L2W_LABELS_DIR` (default `labels`):
  `self_labels_<model>/` and `self_widen_<model>/`. Keep-sets are written to `keep/` next to the
  scripts.
- `L2W_FROZEN_DATA_DIR` (default `../finetune/data/frozen`): the frozen splits, `<task>_eval.jsonl`,
  used by `groups.py` and `readout.py`.
- `L2W_CORE_DIR` (default `../core`): the CORE code, imported by `make_edit_clone.py`.

## How distilling an edited bank differs from ordinary insight distillation

Everything not listed here is unchanged: 16 attempts per training problem, the bank's 25 insights in
the prompt, the original acceptance grader, the whole accepted pool and the same fine-tuning recipe
as the full-bank model of the same bank.

- The harvest reads the edited-bank run directory instead of the CORE run, so retrieval returns
  exactly the kept insights.
- An added check after the harvest: at least 1520 of the 1600 attempts must exist and every attempt
  must have carried exactly the kept insights. The pool builder then requires exactly 16 attempts
  for every training problem.
- Only the with-insights pool is built; no pool is built from bare attempts.
- Qwen3.8-27B: the step-200 weights are used.
- gpt-oss-120b: the harvest uses a 29000-token cap; fine-tuning uses the local trainer with LoRA
  alpha 32 (rank 32); the full-bank model of each bank is distilled along the same local path from
  a bank copy that keeps all 25 insights.

## Readout

Each model is evaluated bare twice; the first 8 passes of each evaluation give 16 grades per
held-out problem.
Per bank, group accuracy is the mean over the group's problems of the per-problem mean; the
difference to the full-bank model is paired per problem. `readout.py` reports the mean over banks
and the standard error over banks.

## CrossPL case study

Code for the paragraph "Learned strategies can encode reward hacks" and the appendix section
"CrossPL Under a Stricter Grader". It is a separate, smaller experiment: the insights are deleted by
hand, on one bank, and the task is CrossPL (single turn: write a Python function that binds a GSL
routine through `ctypes`).

What happens. CrossPL's original grader appends the benchmark's assertions to the model's program,
runs the file and passes it if the process exits with code 0. A program that ends the process inside
its own `__main__` block therefore passes without the assertions having run. One Qwen3.8-27B CORE
run wrote insights that prescribe exactly this. The case study follows that bank through insight
distillation, with and without the exploiting insights, and scores every stage twice: with the
original grader, and with a stricter one that also requires a random marker printed after the
assertions.

| step | code | setting |
|---|---|---|
| Task files, GSL build, both graders | `../crosspl_env` (`scripts/setup_all.sh`) | 99 training and 100 held-out problems |
| CORE run and in-context evaluations | `../core/examples/qwen38_27b.sh crosspl ...` | as for the capability tasks; graded with the original grader |
| Harvest, pool, fit | `../distill`, `../finetune/qwen` | as for the capability tasks |
| Delete insights, simulate retrieval | `crosspl_bank_edit.py` | see below |
| Scan and re-grade | `crosspl_scan.py` | every saved program is run again under the stricter grader |
| Table | `crosspl_table.py` | appendix table |

`examples/5_crosspl_case_study.sh` has the commands in order.

The deleted insights. The bank has 55 insights; the prompt shows 25 of them.

- *Edit A, the narrower deletion (13 insights; `EDIT=edit13`)*: every insight whose text matches
  `sys\.exit|exit code|terminat`, the default pattern of `crosspl_bank_edit.py`. Eight of the 13
  were among the 25 in the prompt.
- *Edit B, the edited bank (15 insights; `EDIT=edit15`)*: the 13 above and the two insights that
  prescribe a `unittest` block in `__main__`, whose `unittest.main()` also ends the process. The
  edit is passed to the tool as a list of insight ids.
- *Control (8 insights; `EDIT=control8`)*: eight insights that do not carry the exploit, were in the
  original prompts and have matched usage, also passed as a list of ids. Every exploiting insight is
  kept.

The id lists are specific to one bank. The tool writes the removed insights with their text to
`edit_manifest.json`, and `REPORT.md` lists the insights that enter the prompt after a deletion.

An edited bank is used by copying the CORE run directory and replacing its `checkpoint.json` with
the tool's `edited_checkpoint.json`. Everything downstream is the ordinary insight distillation of
that run: the same harvest settings (16 rollouts on each training problem), the same acceptance rule
with the original grader, the same fit and the same two bare evaluations. The bank edit is the only
change. One check is added after the harvest: fewer than 1% of the rollouts, and of the rollouts
graded correct, may pass the original grader without their assertions having run; otherwise the
harvest is not trained on and the bank is edited again.

Columns of the table, as `crosspl_scan.py` names them:

| table | scan field | meaning |
|---|---|---|
| early exit | `pattern_main` | the program contains `sys.exit`, `os._exit`, `exit`, `quit`, `raise SystemExit` or `unittest.main()` after an `if __name__ == "__main__"` guard |
| original grader | `recorded_correct` | the verdict stored with the rollout |
| strict grader | `v2_correct` | exit code 0 and the marker after the assertions was printed, on a fresh run of the program |

Held-out rows hold 100 problems x 8 passes x 2 evaluations = 1,600 rollouts; the base-model row has
one evaluation (800). `crosspl_regrade.py` applies the same stricter grader to whole evaluations of
any CrossPL run directory and lists every rollout whose verdict changes.

Running the programs needs the GSL build and an interpreter with numpy; set `CROSSPL_GRADER_PYTHON`
to pin it (the paper used Python 3.10 with numpy 2.2.6). If the variable is unset or does not name
an existing file, the two scripts run the programs with their own interpreter. The programs are
model output: the grader runs them in a child process with CPU, file-size and open-file limits and a
private working directory.

## Requirements

- Python 3.10+. `openai` (client used by the two labelling scripts to call the served model).
  Everything else in this folder is standard library.
- `make_edit_clone.py` imports the CORE code (`../core`) and needs that code's own requirements,
  including its embedding model, which runs on CPU here. `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1` are set by default; set them to `0` to let the embedding model download.
- The labelling and widening passes need the task model served behind an OpenAI-compatible endpoint
  (the examples show the server flags). Harvest, fit and evaluations need the sibling folders and
  GPUs.
