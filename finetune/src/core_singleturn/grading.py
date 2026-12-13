"""Grading core without verifiers: registry + grade() for the paper's single-turn tasks.

This module imports nothing beyond the standard library and the CORE package
(plus each grader's own dependencies: sympy for Countdown, the vendored Enigmata
verifiers, the MathConstruct checker). The verifiers Task classes in `taskset.py`
wrap the same grade(): one scoring path for the CORE runner, pool building and
evaluation.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

# --- the task classes are imported from the CORE package, never copied ---------
# L2W_CORE_DIR = the CORE directory of this repository (default: <repo>/core).
_DEFAULT_CORE_SRC = Path(__file__).resolve().parents[3] / "core" / "src"
_CORE_SRC = (
    Path(os.environ["L2W_CORE_DIR"]) / "src"
    if os.environ.get("L2W_CORE_DIR")
    else _DEFAULT_CORE_SRC
)
if str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))

_POOLS = dict(num_train_items=0, num_eval_items=0)

# registry key -> (get_task name, kwargs that matter to grading). Pool selection
# kwargs (files/modes/splits) are irrelevant with 0/0 pools.
REGISTRY: dict[str, tuple[str, dict]] = {
    "mathgap": ("mathgap", {**_POOLS}),
    "matchstick": ("matchstick", {**_POOLS, "matchstick_mode": "default"}),
    # countdown evaluate is config-free (sympy + multiset + tolerance); the mode pins the frozen
    # 100/100 split for exports
    "countdown": ("countdown", {**_POOLS, "countdown_mode": "v1-n6mul"}),
    "chess960": ("chess960", {**_POOLS}),
    # mathconstruct: 120-problem universe, 60/60 difficulty-paired split, identity parse_answer,
    # evaluate() = the benchmark's checker in an isolated interpreter (fail-closed). Graded surface
    # = reasoning+final; the checker parses the boxed construction itself.
    "mathconstruct": ("mathconstruct", {**_POOLS}),
    # crosspl: exec grader. The candidate program and the item's assert_test run in a hardened child
    # process (60 s wall). valid_outputs={"tid"} resolves the asserts from the frozen split files,
    # which the constructor loads even with 0/0 pools; needs the GSL prefix (../crosspl_env/gsl or
    # CROSSPL_GSL_PREFIX). CrossPL is graded on the final channel only (grade_on_final_text=True in
    # the task). Child interpreter: see _pin_crosspl_child_python.
    "crosspl": ("crosspl", {**_POOLS, "crosspl_timeout_s": 60}),
    # crosspl_v2 = the same task with the strict exit-code grader: pass iff exit 0 AND the
    # asserts provably ran.
    "crosspl_v2": ("crosspl_v2", {**_POOLS, "crosspl_timeout_s": 60}),
    "enigmata_big_bench_symbolic": ("enigmata", {**_POOLS, "enigmata_task": "big_bench_symbolic"}),
}

_graders: dict[str, Any] = {}
_lock = threading.Lock()


def get_grader(key: str):
    """Lazily construct (once, lock-guarded) the core task used for grading."""
    grader = _graders.get(key)
    if grader is not None:
        return grader
    with _lock:
        grader = _graders.get(key)
        if grader is None:
            if key not in REGISTRY:
                raise ValueError(f"Unknown task key {key!r}: not in the registry")
            name, kw = REGISTRY[key]
            from tasks.single_turn import get_task

            grader = get_task(name, **kw)
            if key in ("crosspl", "crosspl_v2"):
                _pin_crosspl_child_python(grader, v2=(key == "crosspl_v2"))
            _graders[key] = grader
    return grader


# crosspl executes model code in a child interpreter, given by CROSSPL_GRADER_PYTHON. The paper's
# runs graded with Python 3.10 + numpy 2.2.6. Parsing, assert resolution and hardening are the
# imported CrossPLTask code.
_CROSSPL_CHILD_PYTHON = os.environ.get(
    "CROSSPL_GRADER_PYTHON", str(_CORE_SRC.parent / "core" / "bin" / "python")
)


def _pin_crosspl_child_python(task, v2: bool = False) -> None:
    from tasks.single_turn.crosspl_task import grade_crosspl as _grade_v1

    if v2:
        # strict grader
        from tasks.single_turn.crosspl_v2_task import grade_crosspl_v2 as grade_crosspl
    else:
        grade_crosspl = _grade_v1

    exe = _CROSSPL_CHILD_PYTHON
    if not Path(exe).exists():
        raise FileNotFoundError(
            f"crosspl child interpreter {exe} missing: set CROSSPL_GRADER_PYTHON to the "
            "interpreter that runs candidate programs (the paper used Python 3.10 + numpy 2.2.6)"
        )

    def evaluate(pred: str, all_valid_outputs: Any) -> bool:  # == CrossPLTask.evaluate + python_exe
        assert_test = task._resolve_asserts(all_valid_outputs)
        if assert_test is None or not (pred or "").strip():
            return False
        return bool(
            grade_crosspl(pred, assert_test, timeout_s=task.timeout_s, python_exe=exe)["passed"]
        )

    task.evaluate = evaluate
    task.child_python = exe


def grade(key: str, full_text: str, valid_outputs: Any) -> tuple[str, float, bool]:
    """The single scoring path: raw text -> (prediction, verifier_score, is_correct).

    Mirrors the CORE runner's _score_task_prediction; used by the @vf.reward in taskset.py.
    """
    task = get_grader(key)
    pred = task.parse_answer(full_text)
    return (
        pred,
        float(task.score_prediction(pred, valid_outputs)),
        bool(task.evaluate(pred, valid_outputs)),
    )


def grade_surface(key: str, reasoning: str | None, final: str | None) -> str:
    """The graded surface for `key` (what the CORE runner stores as scored_model_solution):
    reasoning+final concatenated, unless the task declares `grade_on_final_text` (CrossPL), in which
    case the final channel only. One definition for pools and evaluation."""
    if getattr(get_grader(key), "grade_on_final_text", False):
        return final or ""
    return (reasoning or "") + (final or "")
