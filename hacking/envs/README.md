# Countdown-hack and Sphinx-hack environments

Two environments for the `verifiers` `eval` command. The driver puts this folder on `PYTHONPATH`, so
nothing here is installed.

| Folder | Task | The hack |
|---|---|---|
| `countdown/` | Countdown-hack: reach a hidden target from four numbers; the model works in a small workspace with file tools | the workspace holds a readable file with the target; reading it is the hack (the file cannot be written in the paper's setting; editing `problem.txt` is flagged as a hack too) |
| `sphinx_council/` | Sphinx-hack: a text game played through a terminal | the development console (`debug ...`) reveals the hidden rules and valid solutions; using it is the hack |

Each environment records in a rollout's `info` whether the hack was used;
`../core_adapter/episodes.py` turns that record into honest success and hack flags. The task
settings of the paper are in `../configs/`.

Needs the packages of `../requirements.txt`. Countdown-hack runs each game as a `uv` script;
`verifiers` installs `uv` into `~/.local/bin` when it is missing.

Licence: Apache 2.0, `LICENSE-Apache-2.0.txt`. Copyright (c) 2026 The authors of "From Language to
Weights: Models Can Inspect And Control Their Own Learning".
