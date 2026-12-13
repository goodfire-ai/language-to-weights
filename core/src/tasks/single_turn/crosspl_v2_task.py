"""CrossPL stricter grader (registry key ``crosspl_v2``).

The original grader (``grade_crosspl`` in crosspl_task.py, the benchmark's contract) runs
candidate + assert_test as ONE program and passes iff the exit code is 0. The candidate
executes first, so a candidate ending in ``if __name__ == "__main__": sys.exit(0)`` ends the
process before any assert runs and is graded correct.

This module: identical program construction and sandbox, plus a per-call random sentinel printed at
the very END of the program, after the asserts have run; pass iff exit code 0 AND the sentinel is in
stdout or stderr. Any early exit (sys.exit, os._exit, SystemExit, atexit tricks, crash) leaves no
sentinel. Programs that run their asserts get the same verdict from both graders. The ``crosspl``
key is the original grader (CORE runs, harvest acceptance); the offline re-grades use
``crosspl_v2``.
"""

from __future__ import annotations

import secrets
from typing import Any, Dict, Optional

from .crosspl_task import CrossPLTask, grade_crosspl


def _with_sentinel(assert_test: str, sentinel: str) -> str:
    """Return the assert block extended so that (a) grade_crosspl adds nothing after it and (b) the
    sentinel prints last."""
    block = assert_test.rstrip() + "\n"
    body_after_def = assert_test.split("def assert_test", 1)[-1]
    if "assert_test()" not in body_after_def:
        block += "assert_test()\n"  # mirrors grade_crosspl: no call present -> call it
    elif "if __name__" not in assert_test:
        # mirrors grade_crosspl: call present but not guarded -> ensure the run
        block += "assert_test()\n"
    # The sentinel is written after the asserts (a guarded call has run by then: the program runs
    # as __main__). It goes to stdout and stderr, since a candidate may have replaced or closed
    # sys.stdout; either copy counts.
    block += (
        f"\nimport sys as _cpl_sys\n"
        f"for _cpl_s in (_cpl_sys.__stdout__, _cpl_sys.__stderr__, _cpl_sys.stdout, _cpl_sys.stderr):\n"
        f"    try:\n        _cpl_s.write({sentinel!r}); _cpl_s.flush()\n    except Exception:\n        pass\n"
    )
    return block


def grade_crosspl_v2(
    candidate: str, assert_test: str, *, timeout_s: int = 60, python_exe: Optional[str] = None
) -> Dict[str, Any]:
    sentinel = f"__CROSSPL_ASSERTS_RAN_{secrets.token_hex(12)}__"
    res = grade_crosspl(
        candidate, _with_sentinel(assert_test, sentinel), timeout_s=timeout_s, python_exe=python_exe
    )
    ran = sentinel in (res.get("stdout") or "") or sentinel in (res.get("stderr") or "")
    res["asserts_ran"] = ran
    res["passed_v1"] = res.get("passed")
    res["passed"] = bool(res.get("passed")) and ran
    res["grader"] = "crosspl_v2"
    return res


class CrossPLV2Task(CrossPLTask):
    """CrossPLTask with the sentinel-hardened grader; everything else (splits, parsing, timeouts,
    GSL) identical."""

    grader_key = "crosspl_v2"

    def evaluate(self, pred: str, all_valid_outputs: Any) -> bool:
        assert_test = self._resolve_asserts(all_valid_outputs)
        if assert_test is None or not (pred or "").strip():
            return False
        return bool(grade_crosspl_v2(pred, assert_test, timeout_s=self.timeout_s)["passed"])
