"""core_singleturn: one grading path for the single-turn CORE tasks, plus a verifiers task wrapper.

`core_singleturn.grading` (REGISTRY / get_grader / grade) does not import verifiers.
The verifiers classes (CoreSTData / CoreSTVfTask) live in `core_singleturn.taskset`
and are exposed lazily here, so importing the grading side never requires the
verifiers package.
"""

from core_singleturn.grading import REGISTRY, get_grader, grade

__all__ = ["REGISTRY", "get_grader", "grade", "CoreSTData", "CoreSTVfTask"]

_LAZY = {"CoreSTData", "CoreSTVfTask"}


def __getattr__(name: str):
    if name in _LAZY:
        from core_singleturn import taskset

        return getattr(taskset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
