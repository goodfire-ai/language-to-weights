"""CORE single-turn task graders as verifiers (v1) tasks: grading-only wrappers.

Grading semantics: the full raw model text goes in, and the reward mirrors the
CORE runner's `_score_task_prediction` exactly:
    verifier_score = score_prediction(parse_answer(text), valid_outputs)   (reward)
    is_correct     = evaluate(parse_answer(text), valid_outputs)           (trace.info)
Graders are `tasks.single_turn.get_task(...)` instances with empty item pools
(parse_answer / evaluate never touch the pools).
"""

from __future__ import annotations

from typing import Any

import verifiers.v1 as vf

# The single scoring path lives in the verifiers-free grading module; only this
# wrapper needs the verifiers package.
from core_singleturn.grading import REGISTRY, get_grader, grade

__all__ = ["REGISTRY", "get_grader", "grade", "CoreSTData", "CoreSTVfTask"]


class CoreSTData(vf.TaskData):
    core_task: str
    task_item_id: str
    valid_outputs: Any  # passthrough, task-shaped (list[str], dict, ...)


class CoreSTVfTask(vf.Task[CoreSTData]):
    @vf.reward
    async def correct(self, trace: vf.Trace) -> float:
        pred, score, ok = grade(self.data.core_task, trace.last_reply, self.data.valid_outputs)
        trace.info["prediction"] = pred
        trace.info["is_correct"] = ok
        return score
