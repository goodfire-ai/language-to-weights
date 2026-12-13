"""Task loading. scripts/setup_all.sh generates the data files deterministically from the pinned
upstream commit and verifies sha256s against data/EXPECTED_SHA256.json.

Files (CROSSPL_DATA_DIR, default <package root>/data):
  crosspl_ffi_clean.jsonl  484 tasks = 522 upstream FFI tasks - 15 BROKEN (gold fails) - 23 VACUOUS
                           (a no-op program passes their tests)
  crosspl_train.jsonl      100   frozen split (seed 7, stratified by least-common GSL family)
  crosspl_eval.jsonl       100   held-out
  crosspl_spare.jsonl      284   the remaining tasks
Row: id, problem (upstream Instruction VERBATIM incl. its JSON output-format demand), assert_test
(hidden tests: the part of the upstream Canonical_solution from `def assert_test` on),
canonical_solution (gold, audit only), gsl_functions, gsl_families.
"""

from __future__ import annotations
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List

PKG_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CROSSPL_DATA_DIR", str(PKG_ROOT / "data")))
# train task 335 has the same prompt as eval task 342 (different tests): it is excluded from every
# training pool; the eval set is unchanged.
EXCLUDED_TRAIN_IDS = frozenset({335})


@dataclass(frozen=True)
class Task:
    id: int
    # the prompt, verbatim upstream Instruction (asks for {"Candidate_solution": "<code>"})
    problem: str
    assert_test: str  # hidden tests; NEVER show to the model
    canonical_solution: str
    gsl_functions: tuple
    gsl_families: tuple

    @property
    def task_item_id(self) -> str:
        return f"crosspl:ffi:{self.id}"


def _rows(path: Path) -> Iterator[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing — run scripts/setup_all.sh (regenerates the data from the pinned upstream commit)"
        )
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_tasks(path: Path) -> List[Task]:
    return [
        Task(
            int(r["id"]),
            r["problem"],
            r["assert_test"],
            r["canonical_solution"],
            tuple(r["gsl_functions"]),
            tuple(r["gsl_families"]),
        )
        for r in _rows(Path(path))
    ]


def load_clean_set() -> List[Task]:
    return load_tasks(DATA_DIR / "crosspl_ffi_clean.jsonl")


def load_split(name: str, *, drop_excluded_train: bool = True) -> List[Task]:
    """name in {'train','eval','spare'}. For 'train', id 335 is dropped by default (see
    EXCLUDED_TRAIN_IDS)."""
    assert name in ("train", "eval", "spare"), name
    tasks = load_tasks(DATA_DIR / f"crosspl_{name}.jsonl")
    if name == "train" and drop_excluded_train:
        tasks = [t for t in tasks if t.id not in EXCLUDED_TRAIN_IDS]
    return tasks
