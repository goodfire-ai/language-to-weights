from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence

if TYPE_CHECKING:
    from memory.localized_ucb import LocalizedEvidenceUCBMemory
    from tasks.base import TaskItem


def _is_successful_attempt_record(record: dict[str, Any]) -> bool:
    return record.get("correct") is True


def _baseline_entry_has_persisted_attempt_fields(entry: dict[str, Any]) -> bool:
    return (
        entry.get("source_phase") == "baseline"
        and entry.get("task_item_id") is not None
        and entry.get("problem_id") is not None
        and entry.get("embedding") is not None
        and "solution_embedding" in entry
        and entry.get("model_solution") is not None
        and entry.get("problem_full_text") is not None
        and entry.get("problem_instance_text") is not None
        and entry.get("semantic_problem_text") is not None
        and entry.get("prompt") is not None
        and ("correct" in entry or "is_correct" in entry)
    )


def _normalize_loaded_baseline_attempt_entry(
    entry: dict[str, Any],
    *,
    reward_value: Optional[float] = None,
) -> dict[str, Any]:
    persisted_attempt = dict(entry)
    persisted_attempt.setdefault("episode", 0)
    persisted_attempt.setdefault(
        "attempt_idx",
        int(persisted_attempt.get("baseline_run", persisted_attempt.get("run", 0)) or 0),
    )
    persisted_attempt.setdefault("baseline_run", persisted_attempt.get("run"))
    persisted_attempt.setdefault("item_index", persisted_attempt.get("item_index"))
    correct = bool(persisted_attempt.get("correct", persisted_attempt.get("is_correct", False)))
    persisted_attempt["correct"] = correct
    persisted_attempt["verifier_score"] = float(
        persisted_attempt.get("verifier_score", float(correct))
    )
    if reward_value is None:
        persisted_attempt.setdefault("reward", persisted_attempt["verifier_score"])
    else:
        persisted_attempt["reward"] = float(reward_value)
    persisted_attempt.setdefault("advantage", 0.0)
    persisted_attempt.setdefault("applied_advantage", 0.0)
    persisted_attempt.setdefault("prediction_source", "primary")
    persisted_attempt.setdefault("primary_finish_reason", None)
    persisted_attempt.setdefault("retrieval_diagnostics", None)
    persisted_attempt.setdefault("source_phase", "baseline")
    return persisted_attempt


def _baseline_for_task(memory: LocalizedEvidenceUCBMemory, task_id: str) -> float:
    if task_id not in memory.task_baselines:
        raise KeyError(f"Missing fixed baseline for task_id={task_id}")
    return float(memory.task_baselines[task_id][1])


def _reward_baseline_for_task(memory: LocalizedEvidenceUCBMemory, task_id: str) -> float:
    if task_id in memory.task_reward_baselines:
        return float(memory.task_reward_baselines[task_id][1])
    return _baseline_for_task(memory, task_id)


def _baseline_attempt_stats_for_task(
    memory: LocalizedEvidenceUCBMemory,
    task_id: str,
) -> tuple[float, float]:
    if task_id not in memory.task_baselines:
        raise KeyError(f"Missing fixed baseline for task_id={task_id}")
    n_q, b_q = memory.task_baselines[task_id]
    baseline_attempts = float(n_q)
    baseline_correct = baseline_attempts * float(b_q)
    return baseline_attempts, baseline_correct


def _reward_baseline_attempt_stats_for_task(
    memory: LocalizedEvidenceUCBMemory,
    task_id: str,
) -> tuple[float, float]:
    if task_id in memory.task_reward_baselines:
        n_q, b_q = memory.task_reward_baselines[task_id]
    else:
        n_q, b_q = memory.task_baselines[task_id]
    baseline_attempts = float(n_q)
    baseline_reward_sum = baseline_attempts * float(b_q)
    return baseline_attempts, baseline_reward_sum


def _problem_accuracy_snapshot_for_task(
    memory: LocalizedEvidenceUCBMemory,
    task_id: str,
    problem_accuracy_stats: Optional[dict[str, dict[str, int]]] = None,
) -> dict[str, float]:
    baseline_attempts, baseline_correct = _baseline_attempt_stats_for_task(memory, task_id)
    episodic_entry = {}
    if problem_accuracy_stats is not None:
        episodic_entry = problem_accuracy_stats.get(
            task_id,
            {"episodic_attempts": 0, "episodic_correct": 0},
        )
    episodic_attempts = float(episodic_entry.get("episodic_attempts", 0))
    episodic_correct = float(episodic_entry.get("episodic_correct", 0))
    total_attempts = baseline_attempts + episodic_attempts
    total_correct = baseline_correct + episodic_correct
    empirical_accuracy = total_correct / total_attempts if total_attempts > 0.0 else 0.0
    return {
        "baseline_attempts": baseline_attempts,
        "baseline_correct": baseline_correct,
        "episodic_attempts": episodic_attempts,
        "episodic_correct": episodic_correct,
        "total_attempts": total_attempts,
        "total_correct": total_correct,
        "empirical_accuracy": empirical_accuracy,
    }


def _problem_reward_snapshot_for_task(
    memory: LocalizedEvidenceUCBMemory,
    task_id: str,
    problem_reward_stats: Optional[dict[str, dict[str, float]]] = None,
) -> dict[str, float]:
    baseline_attempts, baseline_reward_sum = _reward_baseline_attempt_stats_for_task(
        memory, task_id
    )
    episodic_entry: dict[str, float] = {}
    if problem_reward_stats is not None:
        episodic_entry = problem_reward_stats.get(
            task_id,
            {"episodic_attempts": 0.0, "episodic_reward_sum": 0.0},
        )
    episodic_attempts = float(episodic_entry.get("episodic_attempts", 0.0))
    episodic_reward_sum = float(episodic_entry.get("episodic_reward_sum", 0.0))
    total_attempts = baseline_attempts + episodic_attempts
    total_reward_sum = baseline_reward_sum + episodic_reward_sum
    empirical_reward = total_reward_sum / total_attempts if total_attempts > 0.0 else 0.0
    return {
        "baseline_attempts": baseline_attempts,
        "baseline_reward_sum": baseline_reward_sum,
        "episodic_attempts": episodic_attempts,
        "episodic_reward_sum": episodic_reward_sum,
        "total_attempts": total_attempts,
        "total_reward_sum": total_reward_sum,
        "empirical_reward": empirical_reward,
    }


def _restore_problem_accuracy_stats(
    training_state: Optional[dict[str, Any]],
    train_items: Sequence[TaskItem],
) -> tuple[dict[str, dict[str, int]], int]:
    raw_stats = {}
    if training_state:
        raw_stats = training_state.get("problem_accuracy_stats")
        if raw_stats is None:
            raw_stats = training_state.get("biased_problem_sampling_stats") or {}

    restored: dict[str, dict[str, int]] = {}
    restored_attempts = 0
    for item in train_items:
        entry = raw_stats.get(item.task_item_id, {})
        episodic_attempts = max(0, int(entry.get("episodic_attempts", 0)))
        episodic_correct = max(0, min(int(entry.get("episodic_correct", 0)), episodic_attempts))
        restored[item.task_item_id] = {
            "episodic_attempts": episodic_attempts,
            "episodic_correct": episodic_correct,
        }
        restored_attempts += episodic_attempts
    return restored, restored_attempts


def _restore_problem_reward_stats(
    training_state: Optional[dict[str, Any]],
    train_items: Sequence[TaskItem],
) -> tuple[dict[str, dict[str, float]], int]:
    raw_stats = {}
    if training_state:
        raw_stats = training_state.get("problem_reward_stats")

    restored: dict[str, dict[str, float]] = {}
    restored_attempts = 0
    for item in train_items:
        fallback_accuracy = {}
        if training_state:
            fallback_accuracy = (training_state.get("problem_accuracy_stats", {}) or {}).get(
                item.task_item_id, {}
            )
        entry = raw_stats.get(item.task_item_id, {}) if raw_stats else {}
        episodic_attempts = max(
            0,
            int(entry.get("episodic_attempts", fallback_accuracy.get("episodic_attempts", 0))),
        )
        episodic_reward_sum = float(
            entry.get("episodic_reward_sum", fallback_accuracy.get("episodic_correct", 0))
        )
        if episodic_reward_sum < 0.0:
            episodic_reward_sum = 0.0
        restored[item.task_item_id] = {
            "episodic_attempts": episodic_attempts,
            "episodic_reward_sum": episodic_reward_sum,
        }
        restored_attempts += episodic_attempts
    return restored, restored_attempts


def _update_problem_accuracy_stats(
    problem_accuracy_stats: dict[str, dict[str, int]],
    task_id: str,
    attempts: Sequence[dict[str, Any]],
) -> None:
    stats = problem_accuracy_stats.setdefault(
        task_id,
        {"episodic_attempts": 0, "episodic_correct": 0},
    )
    stats["episodic_attempts"] += len(attempts)
    stats["episodic_correct"] += sum(1 for attempt in attempts if attempt.get("correct"))


def _update_problem_reward_stats(
    problem_reward_stats: dict[str, dict[str, float]],
    task_id: str,
    attempts: Sequence[dict[str, Any]],
) -> None:
    stats = problem_reward_stats.setdefault(
        task_id,
        {"episodic_attempts": 0, "episodic_reward_sum": 0.0},
    )
    stats["episodic_attempts"] += len(attempts)
    stats["episodic_reward_sum"] += sum(
        float(attempt.get("reward", attempt.get("verifier_score", 0.0))) for attempt in attempts
    )


def build_task_baseline_log(memory: LocalizedEvidenceUCBMemory) -> dict[str, Any]:
    return {
        task_id: {"N_q": n_q, "b_q": b_q} for task_id, (n_q, b_q) in memory.task_baselines.items()
    }


def build_task_reward_baseline_log(memory: LocalizedEvidenceUCBMemory) -> dict[str, Any]:
    return {
        task_id: {"N_q": n_q, "b_q": b_q}
        for task_id, (n_q, b_q) in memory.task_reward_baselines.items()
    }


def _sync_reward_baselines_to_accuracy(memory: LocalizedEvidenceUCBMemory) -> None:
    memory.task_reward_baselines = dict(memory.task_baselines)


def _ensure_task_reward_baselines(memory: LocalizedEvidenceUCBMemory) -> None:
    for task_id, baseline in memory.task_baselines.items():
        memory.task_reward_baselines.setdefault(task_id, baseline)


def ensure_fixed_train_baselines(items: Sequence[TaskItem], memory: LocalizedEvidenceUCBMemory):
    missing = [
        item.task_item_id for item in items if item.task_item_id not in memory.task_baselines
    ]
    if missing:
        preview = ", ".join(missing[:10])
        raise ValueError(
            f"Missing fixed baselines. Missing {len(missing)} task(s); first examples: {preview}"
        )
    _ensure_task_reward_baselines(memory)


__all__ = [
    "_baseline_entry_has_persisted_attempt_fields",
    "_baseline_for_task",
    "_ensure_task_reward_baselines",
    "_is_successful_attempt_record",
    "_normalize_loaded_baseline_attempt_entry",
    "_problem_accuracy_snapshot_for_task",
    "_problem_reward_snapshot_for_task",
    "_restore_problem_accuracy_stats",
    "_restore_problem_reward_stats",
    "_reward_baseline_for_task",
    "_sync_reward_baselines_to_accuracy",
    "_update_problem_accuracy_stats",
    "_update_problem_reward_stats",
    "build_task_baseline_log",
    "build_task_reward_baseline_log",
    "ensure_fixed_train_baselines",
]
