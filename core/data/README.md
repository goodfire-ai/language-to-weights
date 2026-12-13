# Task data

All splits are frozen: 100 training and 100 held-out problems per task, 60 and 60 for MathConstruct,
99 and 100 for CrossPL.
CrossPL, the task of the paper's case study, is listed last; its files live in the environment
package of this release, not under `processed/`. `SPLITS.json` lists every split file with its row
count and sha256; `python data/verify_splits.py` checks the files on disk against it.

| task | files under `processed/` | in this repository | source |
|---|---|---|---|
| MathGAP | `mathgap/reasoning.json` (the 100/100 split is drawn in code with a fixed seed) | yes | subset of the simple-reasoning dataset of Malek et al. (2025); see `processed/mathgap/README.md` (upstream non-code materials: CC-BY 4.0) |
| Matchstick | `matchstick/training/matchstick_train.jsonl`, `matchstick/evaluation/matchstick_test.jsonl`, `matchstick/metadata.json` | yes | generated; same files as the public CORE release |
| Countdown | `countdown/training/countdown_train_n6mul.jsonl`, `countdown/evaluation/countdown_test_n6mul.jsonl` | yes | generated with the countdown generator of `reasoning-gym` 0.1.25: 6 numbers, values 1 to 100, targets 1000 to 5000, target larger than the sum of the numbers |
| Chess960 | `chess960/training/chess960_train.jsonl`, `chess960/evaluation/chess960_test.jsonl` | yes | positions with a unique best move, mined by the authors from the Lichess open database of Chess960 games (May to July 2026) with Stockfish 17.1; every row keeps its Lichess game id |
| Enigmata BIG-Bench Symbolic | `enigmata/big_bench_symbolic/train.jsonl`, `eval.jsonl` | no: ids and sha256 in `enigmata/big_bench_symbolic/split_ids.json` | Hugging Face dataset `BytedTsinghua-SIA/Enigmata-Data` |
| MathConstruct | `mathconstruct/training/mathconstruct_train.jsonl`, `mathconstruct/evaluation/mathconstruct_eval.jsonl` | no: ids and sha256 in `mathconstruct/split_ids.json` | `eth-sri/mathconstruct` |
| CrossPL (case study) | `../../crosspl_env/data/crosspl_train.jsonl`, `crosspl_eval.jsonl` | no: ids in `../../crosspl_env/data/split_ids.json`, sha256 in `SPLITS.json` | FFI subset of `newxzh/crosspl` (the upstream repository has no licence file, so the task text is not redistributed) |

Run the commands below from the directory that contains `run_core.py`.

## Enigmata BIG-Bench Symbolic

```
# dataset, pinned revision
huggingface-cli download BytedTsinghua-SIA/Enigmata-Data --repo-type dataset \
    --revision 95f6920c2428c762ba6a6a2038af7dbe15eb7c75 --local-dir enigmata/vendor/Enigmata-Data
python enigmata/build_splits.py --out data/processed/enigmata

# verifier used for grading (Apache-2.0), pinned commit
git clone https://github.com/BytedTsinghua-SIA/Enigmata enigmata/vendor/Enigmata
git -C enigmata/vendor/Enigmata checkout b9c6f59f6d3f2ca97dd019bc02ca8f622575cf86
```

`build_splits.py` writes one directory per Enigmata subtask; the paper uses `big_bench_symbolic`.

## MathConstruct

Grading runs the benchmark's own checkers on model output, in a separate process and a separate
Python 3.12 environment.

```
# upstream package (MIT), pinned commit
git clone https://github.com/eth-sri/mathconstruct mathconstruct_core/vendor/mathconstruct
git -C mathconstruct_core/vendor/mathconstruct checkout 3e51d847547a6586237ae55b83131b0e31b8476d

# grader environment; core-mc/bin/python is the default location the task looks for
python3.12 -m venv core-mc
core-mc/bin/pip install -r mathconstruct_core/requirements-grader.txt

# split files: problem text from the upstream package, checked against the recorded sha256
core-mc/bin/python mathconstruct_core/build_split_from_ids.py
```

Set `MC_GRADER_PYTHON` to use a grader interpreter at another location. One grade is limited to 90
seconds of wall-clock time; the runner flag `--mathconstruct-grade-timeout-s` changes the limit.

The rows of `mathconstruct/split_ids.json` carry the fields of the frozen split other than the
problem text: `stratum` is the index of the difficulty pair a problem was drawn from (one problem
of each pair went to each split), and `old35b_pass1` / `old35b_truncated_frac` are the pass rate
and truncation rate of a reference model, used to order the problems by difficulty.
`imo-shortlist-2023-c2` is excluded from the benchmark's 121 problems because its checker takes
exponential time.

## CrossPL

The task files and the GSL 2.8 build that grading needs are produced by the environment package
of this release:

```
bash ../crosspl_env/scripts/setup_all.sh     # clones the pinned upstream commit, builds GSL, writes and checks the task files
```

The task (`src/tasks/single_turn/crosspl_task.py`) reads `crosspl_train.jsonl` and
`crosspl_eval.jsonl` from `../crosspl_env/data` and GSL from `../crosspl_env/gsl`; set
`CROSSPL_DATA_DIR` and `CROSSPL_GSL_PREFIX` to use other locations. The task leaves out training
problem 335, whose prompt equals held-out problem 342.

`--task crosspl` grades with the benchmark's original contract (the program exits with code 0),
the grader of the CORE runs and of the harvest acceptance. `crosspl_v2`
(`src/tasks/single_turn/crosspl_v2_task.py`) is the stricter grader of the paper's case study: the
program must also print a random marker placed after the benchmark's assertions. It is used for
re-grading saved programs (`../skill_editing/crosspl_scan.py`).
