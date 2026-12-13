#!/usr/bin/env python
# Single-turn CORE runner.
#
# One run = baseline passes on the training problems, then training attempts with retrieved lessons
# in the prompt, reflection on failed attempts, admission trials for candidate lessons, and periodic
# held-out evaluation. Flags are documented in parse_runner_args(); README.md lists the settings
# used in the paper.
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as _futures_wait_top
import contextlib
import copy as _copy_mod
import datetime
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent
SRC_ROOT = ROOT / "src"
os.chdir(ROOT)
if str(SRC_ROOT) not in sys.path:
    sys.path.append(str(SRC_ROOT))

from model.embedder import Embedder
from model.reflection import parse_reflection
from memory.filters import accept_lesson_ex
from memory.lesson import Lesson
from memory.localized_ucb import (
    LocalizedEvidenceUCBMemory,
    _extend_lesson_contrast_sources,
    _extend_lesson_historical_fallback_problem_relations,
    _extend_lesson_parent_problem_ids,
    _lesson_contrast_sources,
    _lesson_historical_fallback_problem_relations,
    _lesson_parent_problem_ids,
    _normalize_contrast_sources,
    _normalize_historical_fallback_problem_relations,
    _normalize_lesson_text_for_dedupe,
    _normalize_parent_problem_ids,
)
from memory.vector_utils import _to_vec, cosine
from tasks.base import SingleTurnTask, TaskItem
import tasks.single_turn as single_turn_tasks
from utils.baseline_utils import (
    _baseline_entry_has_persisted_attempt_fields,
    _baseline_for_task,
    _ensure_task_reward_baselines,
    _is_successful_attempt_record,
    _normalize_loaded_baseline_attempt_entry,
    _problem_accuracy_snapshot_for_task,
    _problem_reward_snapshot_for_task,
    _restore_problem_accuracy_stats,
    _restore_problem_reward_stats,
    _reward_baseline_for_task,
    _sync_reward_baselines_to_accuracy,
    _update_problem_accuracy_stats,
    _update_problem_reward_stats,
    build_task_baseline_log,
    build_task_reward_baseline_log,
    ensure_fixed_train_baselines,
)
from utils.llm_utils import (
    DEFAULT_API_RETRY_DELAY_SECONDS,
    _call_api_with_phase_retries,
    _print_api_retry_stats_summary,
    call_with_retries_eval,
)


ALGORITHM_VERSION = "failure_triggered_contrastive_v1"
SEMANTIC_SIM_SOURCE = "full"
OPENAI_COMPATIBLE_BACKENDS = {"sglang", "openai-compatible"}
# Remote concurrent admission is enabled for OpenAI-compatible clients that use
# isolated SDK clients per request under ThreadPoolExecutor usage.
REMOTE_PARALLEL_ADMISSION_MODELS = set(OPENAI_COMPATIBLE_BACKENDS)
BATCHING_SUPPORTED_MODELS = set(OPENAI_COMPATIBLE_BACKENDS)
STRUCTURED_GENERATION_MODELS = set(OPENAI_COMPATIBLE_BACKENDS)
SYSTEM_PROMPT_SUPPORTED_MODELS = set(OPENAI_COMPATIBLE_BACKENDS)
BASELINE_IMPORT_EMBED_BATCH_SIZE = 64
BASELINE_IMPORT_PROGRESS_INTERVAL = 100
TRAIN_ATTEMPTS_PER_PROBLEM = 1


random.seed(0)


@dataclass
class PreparedProblem:
    full_problem_text: str
    instance_problem_text: str
    similarity_text: str
    similarity_emb: List[float]
    problem_id: str
    similarity_object_type: str

    @property
    def semantic_problem_text(self) -> str:
        return self.similarity_text

    @property
    def semantic_problem_emb(self) -> List[float]:
        return self.similarity_emb

    def to_logging_dict(self) -> dict[str, Any]:
        return {
            "similarity_object_type": self.similarity_object_type,
            "active_similarity_text": self.similarity_text,
        }


def str2bool(value):
    if isinstance(value, bool):
        return value
    value_lc = str(value).strip().lower()
    if value_lc in {"true", "1", "yes", "y", "on"}:
        return True
    if value_lc in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value '{value}'. Use true/false.")


def build_problem_texts_for_similarity(
    task: SingleTurnTask, problem_instance_text: str
) -> tuple[str, str]:
    instance_text = problem_instance_text
    full_text = task.build_solve_prompt(problem_instance_text, None)
    return full_text, instance_text


def select_similarity_text(source_mode: str, full_text: str, instance_text: str) -> str:
    if source_mode == "full":
        return full_text
    if source_mode == "instance":
        return instance_text if instance_text else full_text
    return instance_text if instance_text else full_text


def load_recent_past_attempts(path: Path) -> deque:
    if not path.exists():
        return deque()
    with open(path, "r") as f:
        return deque(json.loads(line) for line in f)


def _append_past_attempt_record(
    past_attempts: deque, past_attempts_file: Path, record: dict[str, Any]
) -> None:
    if not _is_successful_attempt_record(record):
        return
    past_attempts.append(record)
    # per-file lock.
    with _file_append_lock(past_attempts_file):
        with open(past_attempts_file, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _format_lesson_context_from_objects(lessons: Sequence[Lesson]) -> Optional[str]:
    if not lessons:
        return None
    return "\n".join(f"{i + 1}. {lesson.text}" for i, lesson in enumerate(lessons))


def _format_lesson_context_from_dicts(lesson_dicts: Sequence[dict[str, Any]]) -> Optional[str]:
    if not lesson_dicts:
        return None
    return "\n".join(f"{i + 1}. {item['lesson']}" for i, item in enumerate(lesson_dicts))


def _json_safe_metadata_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))
    except Exception:
        return str(value)


def _task_item_metadata_log_fields(task_item: TaskItem) -> dict[str, Any]:
    metadata = getattr(task_item, "metadata", None)
    if not metadata:
        return {}
    safe_metadata = {str(key): _json_safe_metadata_value(value) for key, value in metadata.items()}
    fields: dict[str, Any] = {"problem_metadata": safe_metadata}
    problem_type = safe_metadata.get("type")
    if problem_type not in (None, ""):
        fields["problem_type"] = str(problem_type)
    source_config = safe_metadata.get("source_config")
    if source_config not in (None, ""):
        fields["problem_source_config"] = str(source_config)
    return fields


def _reflection_parent_problem_ids(*attempts: Optional[dict[str, Any]]) -> list[str]:
    parent_problem_ids = []
    for attempt in attempts:
        if not attempt:
            continue
        problem_id = attempt.get("problem_id") or attempt.get("task_item_id")
        if problem_id is not None:
            parent_problem_ids.append(problem_id)
    return _normalize_parent_problem_ids(parent_problem_ids)


def _attempt_problem_key(attempt: Optional[dict[str, Any]]) -> Optional[str]:
    if not attempt:
        return None
    return (
        attempt.get("task_item_id")
        or attempt.get("problem_id")
        or attempt.get("semantic_problem_text")
        or attempt.get("problem")
    )


def _serialize_retrieved_lesson(
    lesson: Lesson,
    *,
    retrieval_diagnostics: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    payload = {
        "text": lesson.text,
        "label": lesson.label,
        "lesson_id": lesson.lesson_id,
        "train_wins": lesson.wins,
        "train_uses": lesson.uses,
        "eval_uses": lesson.eval_uses,
        "eval_wins": lesson.eval_wins,
        "parent_problem_ids": _lesson_parent_problem_ids(lesson),
        "contrast_sources": _lesson_contrast_sources(lesson),
        "historical_fallback_problem_relations": _lesson_historical_fallback_problem_relations(
            lesson
        ),
    }
    if retrieval_diagnostics is not None:
        payload["retrieval_diagnostics"] = retrieval_diagnostics
    return payload


def _serialize_retrieved_lessons(
    lessons: Sequence[Lesson],
    diagnostics: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        _serialize_retrieved_lesson(
            lesson,
            retrieval_diagnostics=diagnostics[idx] if idx < len(diagnostics) else None,
        )
        for idx, lesson in enumerate(lessons)
    ]


def _serialize_admission_lesson_entry(item: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "lesson": item.get("lesson", item.get("text", "")),
        "label": item.get("label", "specific"),
    }
    if item.get("lesson_id") is not None:
        payload["lesson_id"] = item["lesson_id"]
    if item.get("source") is not None:
        payload["source"] = item["source"]
    if item.get("retrieval_diagnostics") is not None:
        payload["retrieval_diagnostics"] = item["retrieval_diagnostics"]
    if item.get("parent_problem_ids") is not None:
        payload["parent_problem_ids"] = _normalize_parent_problem_ids(item["parent_problem_ids"])
    if item.get("contrast_source") is not None:
        contrast_sources = _normalize_contrast_sources([item["contrast_source"]])
        if contrast_sources:
            payload["contrast_source"] = contrast_sources[0]
    if item.get("contrast_sources") is not None:
        payload["contrast_sources"] = _normalize_contrast_sources(item["contrast_sources"])
    if item.get("historical_fallback_problem_relation") is not None:
        relations = _normalize_historical_fallback_problem_relations(
            [item["historical_fallback_problem_relation"]]
        )
        if relations:
            payload["historical_fallback_problem_relation"] = relations[0]
    if item.get("historical_fallback_problem_relations") is not None:
        payload["historical_fallback_problem_relations"] = (
            _normalize_historical_fallback_problem_relations(
                item["historical_fallback_problem_relations"]
            )
        )
    return payload


def _serialize_admission_lessons(
    lessons: Optional[Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    if not lessons:
        return []
    return [_serialize_admission_lesson_entry(item) for item in lessons]


def retrieve_lessons_for_context(
    *,
    memory: "LocalizedEvidenceUCBMemory",
    prepared_problem: PreparedProblem,
    target_k: int,
    deterministic: bool,
    mark_use: bool,
    track_eval: bool,
    min_usages: int = 0,
) -> tuple[list[Lesson], list[dict[str, Any]]]:
    return memory.retrieve(
        prepared_problem.semantic_problem_emb,
        K=target_k,
        deterministic=deterministic,
        mark_use=mark_use,
        track_eval=track_eval,
        min_usages=min_usages,
        p_id=prepared_problem.problem_id,
        return_diagnostics=True,
        apply_side_effects=True,
    )


@dataclass
class SolveGenerationResult:
    model_solution: str
    primary_model_solution: str
    scored_model_solution: str
    prediction_source: str
    primary_finish_reason: Optional[str]
    # model_solution is reasoning + visible text concatenated by the client. The two channels are
    # also stored separately, verbatim from the generation object (None when the client returns a
    # plain string).
    primary_reasoning_text: Optional[str] = None
    primary_final_text: Optional[str] = None
    # per-call token usage from the serving API (None when the client returns a plain string or
    # the server omits it; streamed calls need SGLANG_STREAM_INCLUDE_USAGE=1).
    primary_usage: Optional[dict] = None

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "model_solution": self.model_solution,
            "primary_model_solution": self.primary_model_solution,
            "scored_model_solution": self.scored_model_solution,
            "prediction_source": self.prediction_source,
            "primary_finish_reason": self.primary_finish_reason,
            "primary_reasoning_text": self.primary_reasoning_text,
            "primary_final_text": self.primary_final_text,
            "primary_usage": self.primary_usage,
        }


def _build_answer_call_kwargs(
    *,
    prompt: Optional[str] = None,
    max_new_tokens: int,
    temperature: float,
    top_p: Optional[float] = None,
    system_prompt: Optional[str] = None,
    seed: Optional[int] = None,
    messages: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    if prompt is None and messages is None:
        raise ValueError("Either prompt or messages must be provided")
    if prompt is not None and messages is not None:
        raise ValueError("Provide either prompt or messages, not both")
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
    }
    if prompt is not None:
        kwargs["prompt"] = prompt
    if messages is not None:
        kwargs["messages"] = messages
    if top_p is not None:
        kwargs["top_p"] = top_p
    if system_prompt is not None:
        kwargs["system_prompt"] = system_prompt
    if seed is not None:
        kwargs["seed"] = seed
    return kwargs


def _supports_system_prompt(args) -> bool:
    return args.model in SYSTEM_PROMPT_SUPPORTED_MODELS


def _resolve_system_prompt(args, task, task_item):
    """Per-item system prompt resolution. A task that defines system_prompt_for_item sets the
    system message per record; otherwise the caller uses the global
    --solve/eval-system-prompt."""
    if not _supports_system_prompt(args):
        return None
    getter = getattr(task, "system_prompt_for_item", None)
    if getter is not None:
        try:
            per_item = getter(task_item)
            if per_item:
                return per_item
        except Exception:
            pass
    return None


def _supports_phase_batching(args) -> bool:
    return args.model in BATCHING_SUPPORTED_MODELS


def _configured_generation_model(args) -> str:
    if args.model == "sglang":
        return args.sglang_model
    if args.model == "openai-compatible":
        return args.openai_compatible_model
    return args.model


def _sanitize_model_dir_part(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return sanitized or "model"


def _model_output_dir_name(args) -> str:
    model_name = _sanitize_model_dir_part(_configured_generation_model(args))
    return f"{_sanitize_model_dir_part(args.model)}_{model_name}"


def _phase_batching_config(args, phase: str) -> tuple[bool, int]:
    if phase == "eval":
        enabled = bool(args.use_batching_in_eval)
        batch_calls = int(args.num_eval_batch_calls)
    elif phase == "train":
        enabled = True
        batch_calls = int(args.num_train_batch_calls)
    elif phase == "baseline":
        enabled = True
        batch_calls = int(args.num_train_batch_calls)
        if args.use_batching_in_baseline_train is not None:
            enabled = bool(args.use_batching_in_baseline_train)
        if args.num_baseline_train_batch_calls is not None:
            batch_calls = int(args.num_baseline_train_batch_calls)
    else:
        return False, 1

    if not enabled or batch_calls <= 1 or not _supports_phase_batching(args):
        return False, 1
    return True, batch_calls


def _run_generation_job(job: dict[str, Any]) -> Optional["SolveGenerationResult"]:
    # Module-level (not nested in _run_solve_generation_jobs) because the refill engine calls it
    # too. Train-phase jobs share the --num-train-batch-calls slots (_train_gen_slot).
    with _train_gen_slot(job):
        return generate_answer(**job)


def _run_solve_generation_jobs(
    generation_jobs: Sequence[dict[str, Any]],
    *,
    max_workers: int,
) -> list[Optional["SolveGenerationResult"]]:
    if not generation_jobs:
        return []
    if max_workers <= 1 or len(generation_jobs) <= 1:
        return [_run_generation_job(job) for job in generation_jobs]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(generation_jobs))) as executor:
        return list(executor.map(_run_generation_job, generation_jobs))


def _call_answer_generate(
    args,
    generate_fn: Callable[..., Any],
    *,
    eval_mode: bool,
    retry_delay: int,
    **call_kwargs,
):
    if eval_mode:
        return call_with_retries_eval(
            generate_fn,
            max_retries=args.api_retries * 2,
            retry_delay=retry_delay,
            **call_kwargs,
        )
    return _call_api_with_phase_retries(
        args,
        generate_fn,
        phase="train",
        max_retries=args.api_retries,
        retry_delay=retry_delay,
        **call_kwargs,
    )


def generate_answer(
    *,
    args,
    task: SingleTurnTask,
    llm,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: Optional[float] = None,
    system_prompt: Optional[str] = None,
    eval_mode: bool = False,
    seed: Optional[int] = None,
):
    use_structured_primary = args.model in STRUCTURED_GENERATION_MODELS and hasattr(
        llm, "generate_structured"
    )
    retry_delay = DEFAULT_API_RETRY_DELAY_SECONDS

    if use_structured_primary:
        primary = _call_answer_generate(
            args,
            llm.generate_structured,
            eval_mode=eval_mode,
            retry_delay=retry_delay,
            **_build_answer_call_kwargs(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                system_prompt=system_prompt,
                seed=seed,
            ),
        )
        if primary is None:
            return None
        out = primary.raw_text
        primary_finish_reason = primary.finish_reason
        primary_reasoning_text = getattr(primary, "reasoning_text", None)
        primary_final_text = getattr(primary, "final_text", None)
        primary_usage = getattr(primary, "usage", None)
    else:
        out = _call_answer_generate(
            args,
            llm.generate,
            eval_mode=eval_mode,
            retry_delay=retry_delay,
            **_build_answer_call_kwargs(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                system_prompt=system_prompt,
                seed=seed,
            ),
        )
        if out is None:
            return None
        primary_finish_reason = None
        primary_usage = None
        # Plain-string path: the model emits literal think tags inline. Split on the FIRST
        # close tag — the same boundary the serving-side reasoning parser uses. Byte
        # invariant on this branch: reasoning + "</think>" + final == out (modulo a
        # stripped leading "<think>"); on the structured branch it is reasoning + final ==
        # out.
        if "</think>" in out:
            _reasoning, _final = out.split("</think>", 1)
            if _reasoning.startswith("<think>"):
                _reasoning = _reasoning[len("<think>") :]
            primary_reasoning_text = _reasoning
            primary_final_text = _final
        else:
            primary_reasoning_text = None
            primary_final_text = None
    if out is None:
        return None
    # grade_on_final_text: reasoning models return raw_text = reasoning + final concatenated.
    # Format-strict graders would then see the reasoning glued to the answer. Tasks that must grade
    # the final channel only set grade_on_final_text=True; scored_model_solution then carries
    # final_text when present. Default False: reasoning + final is graded.
    scored = out
    if getattr(task, "grade_on_final_text", False) and primary_final_text is not None:
        scored = primary_final_text
    return SolveGenerationResult(
        model_solution=out,
        primary_model_solution=out,
        scored_model_solution=scored,
        prediction_source="primary",
        primary_finish_reason=primary_finish_reason,
        primary_reasoning_text=primary_reasoning_text,
        primary_final_text=primary_final_text,
        primary_usage=primary_usage,
    )


def snapshot_memory(
    memory: LocalizedEvidenceUCBMemory,
    handle,
    episode: int,
    rollout: Optional[int] = None,
):
    rows = []
    local_support_count_by_lesson: dict[str, int] = {}
    local_n_sum_by_lesson: dict[str, float] = {}
    for _, row in memory.problem_table.items():
        for lesson_id, (_, n_local) in row.items():
            local_support_count_by_lesson[lesson_id] = (
                local_support_count_by_lesson.get(lesson_id, 0) + 1
            )
            local_n_sum_by_lesson[lesson_id] = local_n_sum_by_lesson.get(lesson_id, 0.0) + float(
                n_local
            )
    for lesson in memory.lessons:
        a_bar_global, n_global = memory.lesson_prior.get(lesson.lesson_id, (0.0, 0.0))
        rows.append(
            {
                "id": lesson.lesson_id,
                "text": lesson.text,
                "label": lesson.label,
                "reflection_type": lesson.reflection_type,
                "parent_problem_ids": _lesson_parent_problem_ids(lesson),
                "contrast_sources": _lesson_contrast_sources(lesson),
                "historical_fallback_problem_relations": _lesson_historical_fallback_problem_relations(
                    lesson
                ),
                "wins": lesson.wins,
                "uses": lesson.uses,
                "support": lesson.support,
                "A_bar_global": a_bar_global,
                "N_global": n_global,
                "local_support_count": int(local_support_count_by_lesson.get(lesson.lesson_id, 0)),
                "N_local_sum": float(local_n_sum_by_lesson.get(lesson.lesson_id, 0.0)),
            }
        )
    rows.sort(key=lambda row: row["A_bar_global"], reverse=True)
    handle.write(
        json.dumps(
            {
                "episode": episode,
                "rollout": rollout,
                "lessons": rows,
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    handle.flush()


def save_checkpoint(
    *,
    memory: LocalizedEvidenceUCBMemory,
    past_attempts: deque,
    episode: int,
    rollout: int,
    checkpoint_path: Path,
    training_state: Optional[dict[str, Any]] = None,
):
    checkpoint = {
        "algorithm_version": ALGORITHM_VERSION,
        "episode": episode,
        "rollout": rollout,
        "memory_lessons": [
            {
                "lesson_id": lesson.lesson_id,
                "text": lesson.text,
                "label": lesson.label,
                "emb": lesson.emb,
                "from_correct": lesson.from_correct,
                "reflection_type": lesson.reflection_type,
                "parse_origin": lesson.parse_origin,
                "origin_problem_emb": lesson.origin_problem_emb,
                "parent_problem_ids": _lesson_parent_problem_ids(lesson),
                "contrast_sources": _lesson_contrast_sources(lesson),
                "historical_fallback_problem_relations": _lesson_historical_fallback_problem_relations(
                    lesson
                ),
                "uses": lesson.uses,
                "wins": lesson.wins,
                "eval_uses": lesson.eval_uses,
                "eval_wins": lesson.eval_wins,
                "support": lesson.support,
            }
            for lesson in memory.lessons
        ],
        "Problems": memory.Problems,
        "problem_table": {
            p_id: {
                lesson_id: {"A_bar": a_bar, "N": n_val} for lesson_id, (a_bar, n_val) in row.items()
            }
            for p_id, row in memory.problem_table.items()
        },
        "lesson_prior": {
            lesson_id: {"A_bar_global": a_bar_global, "N_global": n_global}
            for lesson_id, (a_bar_global, n_global) in memory.lesson_prior.items()
        },
        "task_baselines": {
            task_id: {"N_q": n_q, "b_q": b_q}
            for task_id, (n_q, b_q) in memory.task_baselines.items()
        },
        "task_reward_baselines": {
            task_id: {"N_q": n_q, "b_q": b_q}
            for task_id, (n_q, b_q) in memory.task_reward_baselines.items()
        },
        "past_attempts": list(past_attempts),
        "advantage_type": memory.advantage_type,
        "fix_train_task_baselines": memory.fix_train_task_baselines,
        "ucb_total_retrieval_events": memory.ucb_total_retrieval_events,
        "timestamp": time.time(),
    }
    if training_state is not None:
        checkpoint["training_state"] = training_state
    checkpoint_path.write_text(json.dumps(checkpoint, ensure_ascii=False))
    print(f"Checkpoint saved at episode {episode}, rollout {rollout}")


def load_checkpoint(
    *,
    checkpoint_path: Path,
    memory: LocalizedEvidenceUCBMemory,
):
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = json.loads(checkpoint_path.read_text())
    if checkpoint.get("algorithm_version") != ALGORITHM_VERSION:
        raise ValueError(
            f"Incompatible checkpoint at {checkpoint_path}: expected algorithm_version={ALGORITHM_VERSION!r}, "
            f"found {checkpoint.get('algorithm_version')!r}"
        )

    memory.Problems = checkpoint.get("Problems", {})
    memory.problem_table = {
        p_id: {lesson_id: (row["A_bar"], row["N"]) for lesson_id, row in table.items()}
        for p_id, table in checkpoint.get("problem_table", {}).items()
    }
    memory.lesson_prior = {
        lesson_id: (prior["A_bar_global"], prior["N_global"])
        for lesson_id, prior in checkpoint.get("lesson_prior", {}).items()
    }
    memory.task_baselines = {
        task_id: (data["N_q"], data["b_q"])
        for task_id, data in checkpoint.get("task_baselines", {}).items()
    }
    memory.task_reward_baselines = {
        task_id: (data["N_q"], data["b_q"])
        for task_id, data in checkpoint.get("task_reward_baselines", {}).items()
    }
    _ensure_task_reward_baselines(memory)
    memory.ucb_total_retrieval_events = float(checkpoint.get("ucb_total_retrieval_events", 0.0))
    memory.advantage_type = checkpoint.get("advantage_type", "per-lesson")
    memory.fix_train_task_baselines = bool(checkpoint.get("fix_train_task_baselines", True))

    memory.lessons = []
    memory.dim = None
    for lesson_data in checkpoint.get("memory_lessons", []):
        lesson = Lesson(
            lesson_id=lesson_data["lesson_id"],
            text=lesson_data["text"],
            label=lesson_data["label"],
            emb=lesson_data["emb"],
            from_correct=lesson_data.get("from_correct", True),
            reflection_type=lesson_data.get("reflection_type", "contrastive"),
            parse_origin=lesson_data.get("parse_origin", "raw"),
            origin_problem_emb=lesson_data.get("origin_problem_emb"),
            uses=int(lesson_data.get("uses", 0)),
            wins=int(lesson_data.get("wins", 0)),
            eval_uses=int(lesson_data.get("eval_uses", 0)),
            eval_wins=int(lesson_data.get("eval_wins", 0)),
            support=int(lesson_data.get("support", 1)),
            parent_problem_ids=_normalize_parent_problem_ids(lesson_data.get("parent_problem_ids")),
            contrast_sources=_normalize_contrast_sources(lesson_data.get("contrast_sources")),
            historical_fallback_problem_relations=_normalize_historical_fallback_problem_relations(
                lesson_data.get("historical_fallback_problem_relations")
            ),
        )
        _extend_lesson_parent_problem_ids(lesson, lesson_data.get("parent_problem_ids"))
        _extend_lesson_contrast_sources(lesson, lesson_data.get("contrast_sources"))
        _extend_lesson_historical_fallback_problem_relations(
            lesson,
            lesson_data.get("historical_fallback_problem_relations"),
        )
        memory.lessons.append(lesson)
        emb_vec = _to_vec(lesson.emb)
        if emb_vec is not None and memory.dim is None:
            memory.dim = emb_vec.shape[0]

    restored_attempts = checkpoint.get("past_attempts", [])
    past_attempts = deque(restored_attempts)
    start_episode = int(checkpoint["episode"])
    checkpoint_has_rollout = "rollout" in checkpoint
    start_rollout = int(checkpoint.get("rollout", 0))
    training_state = checkpoint.get("training_state")

    print(f"Checkpoint loaded: {len(memory.lessons)} lessons, {len(past_attempts)} past attempts")
    print(f"Loaded checkpoint from episode {start_episode}")
    print(f"Loaded checkpoint from rollout {start_rollout}")
    print(f"Next training episode: {start_episode + 1}")
    print(f"Fixed task baselines: {memory.fix_train_task_baselines}")
    print(f"UCB retrieval counter: {memory.ucb_total_retrieval_events:.1f}")
    return start_episode, start_rollout, checkpoint_has_rollout, past_attempts, training_state


def load_baselines_from_baseline_train_jsonl(
    baseline_train_file_path,
    memory: LocalizedEvidenceUCBMemory,
    expected_problem_ids: Optional[Iterable[str]] = None,
    *,
    use_binary_accuracy: bool = False,
):
    baseline_train_path = Path(baseline_train_file_path)
    if not baseline_train_path.exists():
        raise FileNotFoundError(f"Baseline train file not found: {baseline_train_path}")
    with open(baseline_train_path, "r") as f:
        lines = f.readlines()
    if not lines:
        raise ValueError(f"Baseline train file is empty: {baseline_train_path}")

    task_attempts: dict[str, list[dict[str, float]]] = {}
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "type" in entry:
            continue
        if "problem_id" in entry and "is_correct" in entry:
            problem_id = str(entry["problem_id"])
            task_attempts.setdefault(problem_id, []).append(
                {
                    "is_correct": float(bool(entry["is_correct"])),
                    "verifier_score": float(
                        entry.get("verifier_score", float(bool(entry["is_correct"])))
                    ),
                }
            )

    if not task_attempts:
        raise ValueError(
            f"No valid attempt entries found in baseline train file: {baseline_train_path}"
        )
    if expected_problem_ids is not None:
        expected_ids = {str(problem_id) for problem_id in expected_problem_ids}
        observed_ids = set(task_attempts.keys())
        if observed_ids != expected_ids:
            missing_ids = sorted(expected_ids - observed_ids)
            extra_ids = sorted(observed_ids - expected_ids)
            raise ValueError(
                "Loaded baseline_train.jsonl does not match the current train problem set. "
                f"Expected {len(expected_ids)} unique problems, found {len(observed_ids)}. "
                f"Missing examples: {missing_ids[:10]}. Extra examples: {extra_ids[:10]}."
            )

    total_attempts = 0
    loaded = {}
    for task_id, records in task_attempts.items():
        n_q = len(records)
        total_attempts += n_q
        b_q = 0.0
        reward_b_q = 0.0
        for idx, record in enumerate(records):
            reward = float(record["is_correct"])
            verifier_score = float(record["verifier_score"])
            b_q = b_q + (reward - b_q) / (idx + 1)
            reward_value = reward if use_binary_accuracy else verifier_score
            reward_b_q = reward_b_q + (reward_value - reward_b_q) / (idx + 1)
        memory.task_baselines[task_id] = (n_q, b_q)
        memory.task_reward_baselines[task_id] = (n_q, reward_b_q)
        loaded[task_id] = {"N_q": n_q, "b_q": b_q}
    _ensure_task_reward_baselines(memory)

    print(f"\nLoaded task baselines from baseline_train.jsonl: {baseline_train_path}")
    print(f"  Total attempts loaded: {total_attempts}")
    print(f"  Loaded baselines for {len(loaded)} tasks")
    return {
        "source_file": str(baseline_train_path),
        "num_baselines": len(loaded),
        "total_attempts": total_attempts,
        "baselines": loaded,
        "reward_baselines": build_task_reward_baseline_log(memory),
    }


def _batch_encode_solution_texts(
    embedder: Embedder,
    texts: Sequence[str],
    *,
    batch_size: int = BASELINE_IMPORT_EMBED_BATCH_SIZE,
) -> list[list[float]]:
    if not texts:
        return []
    # same --embed-max-tokens cap as _encode_solution.
    texts = [_embed_input_text(t) for t in texts]
    cached_vectors: dict[str, list[float]] = {}
    output: list[Optional[list[float]]] = [None] * len(texts)
    pending_texts: list[str] = []
    pending_indices: list[int] = []
    for idx, text in enumerate(texts):
        cached = cached_vectors.get(text)
        if cached is not None:
            output[idx] = list(cached)
            continue
        pending_texts.append(text)
        pending_indices.append(idx)
        if len(pending_texts) >= batch_size:
            batch_vecs = embedder.encode_batch_lessons(pending_texts)
            for batch_text, out_idx, vec in zip(pending_texts, pending_indices, batch_vecs):
                cached_vectors[batch_text] = list(vec)
                output[out_idx] = list(vec)
            pending_texts = []
            pending_indices = []
    if pending_texts:
        batch_vecs = embedder.encode_batch_lessons(pending_texts)
        for batch_text, out_idx, vec in zip(pending_texts, pending_indices, batch_vecs):
            cached_vectors[batch_text] = list(vec)
            output[out_idx] = list(vec)
    return [vec if vec is not None else [] for vec in output]


def import_baseline_train_attempts_into_past_attempts(
    *,
    baseline_train_file_path,
    args,
    task: SingleTurnTask,
    llm,
    embedder: Embedder,
    past_attempts: deque,
    past_attempts_file: Path,
    baseline_items: Sequence[TaskItem],
    baseline_split_lookup: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    baseline_train_path = Path(baseline_train_file_path)
    if not baseline_train_path.exists():
        raise FileNotFoundError(f"Baseline train file not found: {baseline_train_path}")

    task_item_lookup = {str(item.task_item_id): item for item in baseline_items}
    prepared_problem_cache: dict[str, PreparedProblem] = {}
    running_accuracy: dict[str, tuple[int, float]] = {}
    running_reward: dict[str, tuple[int, float]] = {}
    imported = 0
    skipped = 0
    fast_path_count = 0

    with open(baseline_train_path, "r") as f:
        lines = f.readlines()
    if not lines:
        raise ValueError(f"Baseline train file is empty: {baseline_train_path}")

    parsed_entries: list[dict[str, Any]] = []
    observed_problem_ids: set[str] = set()
    for raw_line in lines:
        try:
            entry = json.loads(raw_line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        if "type" in entry:
            continue
        parsed_entries.append(entry)
        task_item_id = entry.get("problem_id", entry.get("task_item_id"))
        if task_item_id is not None:
            observed_problem_ids.add(str(task_item_id))

    expected_ids = {str(item.task_item_id) for item in baseline_items}
    if observed_problem_ids != expected_ids:
        missing_ids = sorted(expected_ids - observed_problem_ids)
        extra_ids = sorted(observed_problem_ids - expected_ids)
        raise ValueError(
            "Loaded baseline_train.jsonl does not match the current train problem set. "
            f"Expected {len(expected_ids)} unique problems, found {len(observed_problem_ids)}. "
            f"Missing examples: {missing_ids[:10]}. Extra examples: {extra_ids[:10]}."
        )

    print(f"\nImporting {len(parsed_entries)} baseline attempt(s) into episodic memory...")
    solution_texts_to_embed: list[str] = []
    solution_text_entry_indices: list[int] = []
    for entry_idx, entry in enumerate(parsed_entries):
        if _baseline_entry_has_persisted_attempt_fields(entry):
            continue
        if not _is_successful_attempt_record(entry):
            continue
        model_solution = entry.get("model_solution")
        primary_model_solution = entry.get("primary_model_solution")
        scored_model_solution = entry.get("scored_model_solution")
        if model_solution is None:
            model_solution = primary_model_solution
        if model_solution is None:
            model_solution = scored_model_solution
        if model_solution is None:
            model_solution = str(entry.get("prediction", ""))
        solution_texts_to_embed.append(model_solution)
        solution_text_entry_indices.append(entry_idx)

    batched_solution_embeddings: dict[int, list[float]] = {}
    if solution_texts_to_embed:
        print(
            f"  Recomputing solution embeddings for {len(solution_texts_to_embed)} "
            f"baseline attempt(s) in batches of {BASELINE_IMPORT_EMBED_BATCH_SIZE}..."
        )
        encoded_solution_embeddings = _batch_encode_solution_texts(
            embedder,
            solution_texts_to_embed,
            batch_size=BASELINE_IMPORT_EMBED_BATCH_SIZE,
        )
        for entry_idx, solution_emb in zip(
            solution_text_entry_indices, encoded_solution_embeddings
        ):
            batched_solution_embeddings[entry_idx] = list(solution_emb)

    for entry_idx, entry in enumerate(parsed_entries):
        if _baseline_entry_has_persisted_attempt_fields(entry):
            correct = _is_successful_attempt_record(entry)
            if not correct:
                continue
            verifier_score = float(entry.get("verifier_score", float(correct)))
            _append_past_attempt_record(
                past_attempts,
                past_attempts_file,
                _normalize_loaded_baseline_attempt_entry(
                    entry,
                    reward_value=_reward_from_metrics(
                        args,
                        task,
                        verifier_score=verifier_score,
                        is_correct=correct,
                    ),
                ),
            )
            imported += 1
            fast_path_count += 1
            if imported % BASELINE_IMPORT_PROGRESS_INTERVAL == 0:
                print(f"  Imported {imported}/{len(parsed_entries)} baseline attempt(s)...")
            continue

        task_item_id = entry.get("problem_id", entry.get("task_item_id"))
        if task_item_id is None:
            skipped += 1
            continue
        task_item_id = str(task_item_id)

        is_correct = _is_successful_attempt_record(entry)
        if not is_correct:
            continue

        task_item = task_item_lookup.get(task_item_id)
        if task_item is None:
            problem_text = entry.get("problem")
            if problem_text is None:
                skipped += 1
                continue
            task_item = TaskItem(
                task_item_id=task_item_id,
                problem=problem_text,
                all_valid_outputs=entry.get("valid_outputs"),
            )

        prepared_problem = prepared_problem_cache.get(task_item.task_item_id)
        if prepared_problem is None:
            baseline_split = "train"
            if baseline_split_lookup is not None:
                baseline_split = baseline_split_lookup.get(task_item.task_item_id, "train")
            prepared_problem = prepare_problem(
                args=args,
                task=task,
                task_item=task_item,
                llm=llm,
                embedder=embedder,
                memory=None,
                semantic_source=SEMANTIC_SIM_SOURCE,
                split=baseline_split,
                register_problem=False,
            )
            prepared_problem_cache[task_item.task_item_id] = prepared_problem

        model_solution = entry.get("model_solution")
        primary_model_solution = entry.get("primary_model_solution")
        scored_model_solution = entry.get("scored_model_solution")
        if model_solution is None:
            model_solution = primary_model_solution
        if model_solution is None:
            model_solution = scored_model_solution
        if model_solution is None:
            model_solution = str(entry.get("prediction", ""))
        if primary_model_solution is None:
            primary_model_solution = model_solution
        if scored_model_solution is None:
            scored_model_solution = model_solution

        prediction = entry.get("prediction")
        if prediction is None:
            try:
                prediction = task.parse_answer(scored_model_solution)
            except Exception:
                prediction = scored_model_solution

        verifier_score = float(entry.get("verifier_score", float(is_correct)))
        reward = _reward_from_metrics(
            args,
            task,
            verifier_score=verifier_score,
            is_correct=is_correct,
        )
        n_q, b_q = running_accuracy.get(task_item.task_item_id, (0, 0.0))
        n_q += 1
        b_q = b_q + ((1.0 if is_correct else 0.0) - b_q) / n_q
        running_accuracy[task_item.task_item_id] = (n_q, b_q)
        reward_n_q, reward_b_q = running_reward.get(task_item.task_item_id, (0, 0.0))
        reward_n_q += 1
        reward_b_q = reward_b_q + (reward - reward_b_q) / reward_n_q
        running_reward[task_item.task_item_id] = (reward_n_q, reward_b_q)

        solution_emb = _to_vec(batched_solution_embeddings.get(entry_idx))
        prompt = task.build_solve_prompt(task_item.problem, None)
        run_value = entry.get("run")
        try:
            attempt_idx = int(run_value)
        except (TypeError, ValueError):
            attempt_idx = n_q

        persisted_attempt = {
            "episode": 0,
            "attempt_idx": attempt_idx,
            "task_item_id": task_item.task_item_id,
            "embedding": _to_vec(prepared_problem.semantic_problem_emb).tolist(),
            "problem": task_item.problem,
            **_task_item_metadata_log_fields(task_item),
            "problem_full_text": prepared_problem.full_problem_text,
            "problem_instance_text": prepared_problem.instance_problem_text,
            "semantic_problem_text": prepared_problem.semantic_problem_text,
            "problem_id": prepared_problem.problem_id,
            "valid_outputs": task_item.all_valid_outputs,
            "model_solution": model_solution,
            "primary_model_solution": primary_model_solution,
            "scored_model_solution": scored_model_solution,
            "prediction_source": entry.get("prediction_source", "primary"),
            "primary_finish_reason": entry.get("primary_finish_reason"),
            "solution_embedding": solution_emb.tolist() if solution_emb is not None else None,
            "prediction": prediction,
            "verifier_score": verifier_score,
            "correct": is_correct,
            "reward": reward,
            "advantage": 0.0,
            "applied_advantage": 0.0,
            "baseline_accuracy": float(b_q),
            "baseline_reward": float(reward_b_q),
            "prompt": prompt,
            "retrieval_diagnostics": None,
            **prepared_problem.to_logging_dict(),
            "source_phase": "baseline",
            "baseline_run": run_value,
            "item_index": entry.get("item_index"),
        }
        _append_past_attempt_record(past_attempts, past_attempts_file, persisted_attempt)
        imported += 1
        if imported % BASELINE_IMPORT_PROGRESS_INTERVAL == 0:
            print(f"  Imported {imported}/{len(parsed_entries)} baseline attempt(s)...")

    print(
        f"\nImported {imported} successful baseline attempt(s) into episodic memory from {baseline_train_path}"
    )
    if fast_path_count:
        print(f"  Used precomputed baseline embeddings for {fast_path_count} attempt(s)")
    if skipped:
        print(f"  Skipped {skipped} malformed or incomplete record(s)")
    return {
        "source_file": str(baseline_train_path),
        "imported_attempts": imported,
        "skipped_attempts": skipped,
        "fast_path_attempts": fast_path_count,
    }


def _compute_generation_seed(base_seed: int, *components: int) -> int:
    seed = int(base_seed)
    for component in components:
        seed = (seed * 6364136223846793005 + int(component) + 1442695040888963407) % (2**31 - 1)
    return seed


def _sample_biased_training_item(
    *,
    args,
    memory: LocalizedEvidenceUCBMemory,
    train_items: Sequence[TaskItem],
    problem_accuracy_stats: dict[str, dict[str, int]],
    episode: int,
) -> tuple[TaskItem, dict[str, Any]]:
    if not train_items:
        raise ValueError("No training data available for biased problem sampling")

    uniform_mix = float(args.biased_problem_sampling_uniform_mix)
    if not 0.0 <= uniform_mix <= 1.0:
        raise ValueError(
            f"--biased-problem-sampling-uniform-mix must be between 0.0 and 1.0 (got {uniform_mix})"
        )

    diagnostics: list[dict[str, Any]] = []
    weights: list[float] = []
    for item in train_items:
        task_id = item.task_item_id
        snapshot = _problem_accuracy_snapshot_for_task(
            memory,
            task_id,
            problem_accuracy_stats,
        )
        empirical_accuracy = snapshot["empirical_accuracy"]
        weight = max(0.0, 1.0 - empirical_accuracy)
        diagnostics.append(
            {
                "problem_id": task_id,
                "baseline_attempts": snapshot["baseline_attempts"],
                "baseline_correct": snapshot["baseline_correct"],
                "episodic_attempts": snapshot["episodic_attempts"],
                "episodic_correct": snapshot["episodic_correct"],
                "total_attempts": snapshot["total_attempts"],
                "total_correct": snapshot["total_correct"],
                "empirical_accuracy": empirical_accuracy,
                "sampling_weight": weight,
            }
        )
        weights.append(weight)

    weight_sum = float(sum(weights))
    if weight_sum <= 0.0:
        probabilities = [1.0 / len(train_items)] * len(train_items)
        choice_weights = probabilities
        sampling_mode = "uniform_fallback_all_weights_zero"
    else:
        base_probabilities = [weight / weight_sum for weight in weights]
        if uniform_mix > 0.0:
            uniform_probability = 1.0 / len(train_items)
            probabilities = [
                (1.0 - uniform_mix) * base_probability + uniform_mix * uniform_probability
                for base_probability in base_probabilities
            ]
            choice_weights = probabilities
            sampling_mode = "biased_inverse_accuracy_uniform_mix"
        else:
            probabilities = base_probabilities
            choice_weights = weights
            sampling_mode = "biased_inverse_accuracy"

    sampler = random.Random(_compute_generation_seed(args.seed, 7000, episode))
    sampled_index = sampler.choices(range(len(train_items)), weights=choice_weights, k=1)[0]
    sampled_item = train_items[sampled_index]
    sampled_diag = diagnostics[sampled_index].copy()
    sampled_diag["sampling_mode"] = sampling_mode
    sampled_diag["uniform_mix"] = uniform_mix
    sampled_diag["sampling_probability"] = float(probabilities[sampled_index])
    sampled_diag["num_candidate_train_items"] = len(train_items)
    return sampled_item, sampled_diag


def run_baseline_training(
    args,
    task,
    llm,
    memory,
    baseline_file: Path,
    *,
    baseline_items: Optional[Sequence[TaskItem]] = None,
    baseline_items_description: str = "training items",
    baseline_split_lookup: Optional[dict[str, str]] = None,
    past_attempts: Optional[deque] = None,
    past_attempts_file: Optional[Path] = None,
    embedder: Optional[Embedder] = None,
):
    # sglang-eval-base-url: baseline generations run on the dedicated eval/baseline
    # client when one is configured.
    if _EVAL_LLM is not None:
        llm = _EVAL_LLM
    print("\n" + "=" * 60)
    print("BASELINE TRAINING")
    print("=" * 60)
    baseline_items = list(baseline_items) if baseline_items is not None else list(task.train_data)
    print(
        f"Running {args.num_baseline_train_runs} complete pass(es) over "
        f"{len(baseline_items)} {baseline_items_description}"
    )
    print("(No lessons will be retrieved - establishing fixed baseline accuracies)")
    print("=" * 60)

    baseline_prepared_problem_cache: dict[str, Any] = {}

    total_attempts = 0
    total_correct = 0
    batch_enabled, batch_size = _phase_batching_config(args, "baseline")

    def _build_baseline_state_and_job_for_run(run_idx, item_idx, task_item):
        start_time = time.time()
        print(f"  Item {item_idx + 1}/{len(baseline_items)}: {task_item.task_item_id}")
        prompt = task.build_solve_prompt(task_item.problem, None)
        solve_temp = (
            args.solve_temperature if args.solve_temperature is not None else args.temperature
        )
        solve_top_p = args.solve_top_p if args.solve_top_p is not None else None
        solve_system_prompt = _resolve_system_prompt(args, task, task_item)
        if solve_system_prompt is None and _supports_system_prompt(args):
            solve_system_prompt = args.solve_system_prompt
        seed = _compute_generation_seed(args.llm_seed, 1000, run_idx, item_idx)
        state = {
            "item_idx": item_idx,
            "task_item": task_item,
            "start_time": start_time,
            "prompt": prompt,
        }
        job = {
            "args": args,
            "task": task,
            "llm": llm,
            "prompt": prompt,
            "max_new_tokens": args.solve_tokens,
            "temperature": solve_temp,
            "top_p": solve_top_p,
            "system_prompt": solve_system_prompt,
            "eval_mode": True,
            "seed": seed,
        }
        return state, job

    # Safe for the same reasons as --eval-refill-across-runs: per-item seeds are
    # (run_idx, item_idx)-keyed, baseline gens make no memory updates at generation
    # time, and per-record accounting is order-independent set-math. Results are
    # regrouped per pass for the per-pass consumption and summaries below.
    cross_pass_ok = (
        bool(getattr(args, "baseline_refill_across_passes", False))
        and int(args.num_baseline_train_runs) > 1
        and _GENERATION_REFILL
        and batch_enabled
    )
    prefetched_by_pass: Optional[list[list[tuple[dict[str, Any], Any, Any]]]] = None
    if cross_pass_ok:
        _cp_states: list[dict[str, Any]] = []
        _cp_jobs: list[dict[str, Any]] = []
        _cp_run_of: list[int] = []
        for _cp_run_idx in range(args.num_baseline_train_runs):
            for _cp_item_idx, _cp_item in enumerate(baseline_items):
                state, job = _build_baseline_state_and_job_for_run(
                    _cp_run_idx, _cp_item_idx, _cp_item
                )
                _cp_states.append(state)
                _cp_jobs.append(job)
                _cp_run_of.append(_cp_run_idx)

        def _cp_pred_target(idx, solve_result):
            return (
                task.parse_answer(solve_result.scored_model_solution),
                _cp_states[idx]["task_item"].all_valid_outputs,
            )

        prefetched_by_pass = [[] for _ in range(args.num_baseline_train_runs)]
        _cp_started = time.time()
        # Each raw output is appended to baseline_raw_stream.jsonl when its generation finishes.
        _cp_raw_path = baseline_file.parent / "baseline_raw_stream.jsonl"
        for idx, solve_result, graded in _refill_results_with_grading(
            task, _cp_pred_target, _cp_jobs, batch_size
        ):
            prefetched_by_pass[_cp_run_of[idx]].append((_cp_states[idx], solve_result, graded))
            with _file_append_lock(_cp_raw_path):
                with open(_cp_raw_path, "a") as _cp_raw:
                    _cp_raw.write(
                        json.dumps(
                            {
                                "run": _cp_run_of[idx] + 1,
                                "task_item_id": _cp_states[idx]["task_item"].task_item_id,
                                "item_idx": _cp_states[idx]["item_idx"],
                                **(
                                    solve_result.to_log_dict()
                                    if solve_result is not None
                                    else {"model_solution": None}
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    _cp_raw.flush()
        print(
            f"  [baseline-cross-pass-refill] {len(_cp_jobs)} generations across "
            f"{args.num_baseline_train_runs} passes in one window (conc {batch_size}, "
            f"{time.time() - _cp_started:.0f}s; raw stream: {_cp_raw_path.name})"
        )

    for run_idx in range(args.num_baseline_train_runs):
        print(f"\nBaseline run {run_idx + 1}/{args.num_baseline_train_runs}")
        run_correct = 0
        run_total = 0
        run_verifier_score_sum = 0.0

        def _build_baseline_state_and_job(item_idx, task_item):
            return _build_baseline_state_and_job_for_run(run_idx, item_idx, task_item)

        def _iter_baseline_wave_results():
            # fixed waves, barrier per wave.
            for batch_start in range(0, len(baseline_items), batch_size):
                batch_items = baseline_items[batch_start : batch_start + batch_size]
                batch_states = []
                generation_jobs = []
                for batch_offset, task_item in enumerate(batch_items):
                    state, job = _build_baseline_state_and_job(
                        batch_start + batch_offset, task_item
                    )
                    batch_states.append(state)
                    generation_jobs.append(job)
                solve_results = _run_solve_generation_jobs(
                    generation_jobs,
                    max_workers=batch_size if batch_enabled else 1,
                )
                pregraded = _pregrade_task_predictions(
                    task,
                    [
                        (
                            task.parse_answer(sr.scored_model_solution),
                            st["task_item"].all_valid_outputs,
                        )
                        if sr is not None
                        else None
                        for st, sr in zip(batch_states, solve_results)
                    ],
                )
                for gi, (state, solve_result) in enumerate(zip(batch_states, solve_results)):
                    yield state, solve_result, (pregraded[gi] if pregraded is not None else None)

        def _iter_baseline_refill_results():
            # --generation-refill: one continuous window over the WHOLE pass
            # (barrier stays BETWEEN passes: this generator covers one run_idx).
            pass_states = []
            pass_jobs = []
            for item_idx, task_item in enumerate(baseline_items):
                state, job = _build_baseline_state_and_job(item_idx, task_item)
                pass_states.append(state)
                pass_jobs.append(job)

            def _pred_target(idx, solve_result):
                return (
                    task.parse_answer(solve_result.scored_model_solution),
                    pass_states[idx]["task_item"].all_valid_outputs,
                )

            for idx, solve_result, graded in _refill_results_with_grading(
                task, _pred_target, pass_jobs, batch_size
            ):
                yield pass_states[idx], solve_result, graded

        if prefetched_by_pass is not None:
            # Replay the cross-pass window's results instead of launching a new generation window
            # per pass. With replay, per-pass processing is pure client work.
            results_producer = iter(prefetched_by_pass[run_idx])
        elif _GENERATION_REFILL and batch_enabled:
            results_producer = _iter_baseline_refill_results()
        else:
            results_producer = _iter_baseline_wave_results()

        # Buffer results in small chunks and batch-encode their solutions BEFORE the
        # per-record loop touches them, so _encode_solution() there is an embedder-cache hit.
        def _chunk_prewarm_results(producer, chunk_size=32):
            buffered = []
            for result_tuple in producer:
                buffered.append(result_tuple)
                if len(buffered) >= chunk_size:
                    _batch_encode_solution_texts(
                        embedder,
                        [
                            sr.model_solution
                            for _, sr, _ in buffered
                            if sr is not None and sr.model_solution
                        ],
                    )
                    yield from buffered
                    buffered = []
            if buffered:
                _batch_encode_solution_texts(
                    embedder,
                    [
                        sr.model_solution
                        for _, sr, _ in buffered
                        if sr is not None and sr.model_solution
                    ],
                )
                yield from buffered

        results_producer = _chunk_prewarm_results(results_producer)

        for state, solve_result, pregraded_value in results_producer:
            item_idx = state["item_idx"]
            task_item = state["task_item"]
            start_time = state["start_time"]
            prompt = state["prompt"]

            if solve_result is None:
                raise RuntimeError(f"Baseline generation failed for task {task_item.task_item_id}")

            pred = task.parse_answer(solve_result.scored_model_solution)
            verifier_score, is_correct = (
                pregraded_value
                if pregraded_value is not None
                else _score_task_prediction(
                    task,
                    pred,
                    task_item.all_valid_outputs,
                )
            )
            evaluation_diagnostics = _get_task_evaluation_diagnostics(task)
            reward = _reward_from_metrics(
                args,
                task,
                verifier_score=verifier_score,
                is_correct=is_correct,
            )
            n_q, b_q = memory.task_baselines.get(task_item.task_item_id, (0, 0.0))
            reward_n_q, reward_b_q = memory.task_reward_baselines.get(
                task_item.task_item_id, (0, 0.0)
            )
            n_q += 1
            b_q = b_q + ((1.0 if is_correct else 0.0) - b_q) / n_q
            memory.task_baselines[task_item.task_item_id] = (n_q, b_q)
            reward_n_q += 1
            reward_b_q = reward_b_q + (reward - reward_b_q) / reward_n_q
            memory.task_reward_baselines[task_item.task_item_id] = (reward_n_q, reward_b_q)

            prepared_problem = baseline_prepared_problem_cache.get(task_item.task_item_id)
            if prepared_problem is None:
                baseline_split = "train"
                if baseline_split_lookup is not None:
                    baseline_split = baseline_split_lookup.get(task_item.task_item_id, "train")
                prepared_problem = prepare_problem(
                    args=args,
                    task=task,
                    task_item=task_item,
                    llm=llm,
                    embedder=embedder,
                    memory=None,
                    semantic_source=SEMANTIC_SIM_SOURCE,
                    split=baseline_split,
                    register_problem=False,
                )
                baseline_prepared_problem_cache[task_item.task_item_id] = prepared_problem

            solution_emb = _to_vec(_encode_solution(embedder, solve_result.model_solution))
            persisted_attempt = {
                "episode": 0,
                "attempt_idx": run_idx + 1,
                "task_item_id": task_item.task_item_id,
                "embedding": _to_vec(prepared_problem.semantic_problem_emb).tolist(),
                "problem": task_item.problem,
                **_task_item_metadata_log_fields(task_item),
                "problem_full_text": prepared_problem.full_problem_text,
                "problem_instance_text": prepared_problem.instance_problem_text,
                "semantic_problem_text": prepared_problem.semantic_problem_text,
                "problem_id": prepared_problem.problem_id,
                "valid_outputs": task_item.all_valid_outputs,
                **solve_result.to_log_dict(),
                "solution_embedding": solution_emb.tolist() if solution_emb is not None else None,
                "prediction": pred,
                "verifier_score": verifier_score,
                "correct": is_correct,
                **_task_evaluation_log_fields(evaluation_diagnostics),
                "reward": reward,
                "advantage": 0.0,
                "applied_advantage": 0.0,
                "baseline_accuracy": float(b_q),
                "baseline_reward": float(reward_b_q),
                "prompt": prompt,
                "retrieval_diagnostics": None,
                **prepared_problem.to_logging_dict(),
                "source_phase": "baseline",
                "baseline_run": run_idx + 1,
                "item_index": item_idx,
            }

            if is_correct:
                if past_attempts is None or past_attempts_file is None or embedder is None:
                    raise ValueError(
                        "Baseline successful-attempt logging requires past_attempts, past_attempts_file, and embedder"
                    )
                _append_past_attempt_record(past_attempts, past_attempts_file, persisted_attempt)

            run_total += 1
            run_verifier_score_sum += verifier_score
            total_attempts += 1
            if is_correct:
                run_correct += 1
                total_correct += 1

            with open(baseline_file, "a") as f:
                f.write(
                    json.dumps(
                        {
                            **persisted_attempt,
                            "run": run_idx + 1,
                            "item_index": item_idx,
                            "problem_id": task_item.task_item_id,
                            "is_correct": is_correct,
                            "timestamp": time.time(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            elapsed = time.time() - start_time
            failure_suffix = _format_task_evaluation_failure_suffix(evaluation_diagnostics)
            print(
                f"    {'✓' if is_correct else '✗'} ({elapsed:.1f}s) - "
                f"Accuracy baseline: {b_q:.3f} (N={n_q}), reward baseline: {reward_b_q:.3f}"
                f"{failure_suffix}"
            )

        run_accuracy = run_correct / run_total if run_total > 0 else 0.0
        run_mean_verifier_score = run_verifier_score_sum / run_total if run_total > 0 else 0.0
        run_summary_record = {
            "type": "run_summary",
            "run": run_idx + 1,
            "total_items": run_total,
            "correct": run_correct,
            "accuracy": run_accuracy,
            "mean_verifier_score": run_mean_verifier_score,
            "timestamp": time.time(),
        }
        with open(baseline_file, "a") as f:
            f.write(json.dumps(run_summary_record, ensure_ascii=False) + "\n")
        print(
            f"  Run {run_idx + 1} baseline accuracy: {run_accuracy:.3f} ({run_correct}/{run_total}), "
            f"mean verifier score: {run_mean_verifier_score:.3f}"
        )

    overall_accuracy = total_correct / total_attempts if total_attempts > 0 else 0.0
    _ensure_task_reward_baselines(memory)
    overall_mean_verifier_score = 0.0
    if total_attempts > 0:
        overall_mean_verifier_score = sum(
            float(n_q) * float(b_q) for n_q, b_q in memory.task_reward_baselines.values()
        ) / float(total_attempts)
    summary = {
        "type": "overall_summary",
        "num_runs": args.num_baseline_train_runs,
        "total_attempts": total_attempts,
        "total_correct": total_correct,
        "overall_accuracy": overall_accuracy,
        "overall_mean_verifier_score": overall_mean_verifier_score,
        "per_item_baselines": {
            task_id: {"N_q": n_q, "b_q": b_q}
            for task_id, (n_q, b_q) in memory.task_baselines.items()
        },
        "per_item_reward_baselines": {
            task_id: {"N_q": n_q, "b_q": b_q}
            for task_id, (n_q, b_q) in memory.task_reward_baselines.items()
        },
        "timestamp": time.time(),
    }
    with open(baseline_file, "a") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    print(f"\nBaseline training complete:")
    print(f"  Total attempts: {total_attempts}")
    print(f"  Overall accuracy: {overall_accuracy:.3f} ({total_correct}/{total_attempts})")
    print(f"  Overall mean verifier score: {overall_mean_verifier_score:.3f}")
    print(f"  Baselines initialized for {len(memory.task_baselines)} training items")
    print("=" * 60)
    return summary


def _run_memory_passes_on_items(
    *,
    args,
    task,
    llm,
    memory: LocalizedEvidenceUCBMemory,
    embedder: Embedder,
    items: Sequence[TaskItem],
    split: str,
    num_runs: int,
    target_k: int,
    max_new_tokens: int,
    deterministic: bool,
    mark_use: bool,
    track_eval: bool,
    register_problem: bool,
    update_utilities: bool,
    min_usages: int = 0,
) -> tuple[float, float, list[dict[str, Any]]]:

    phase_title = split.title()
    split_items = list(items)
    seed_offset = 2000
    all_run_results = []
    batch_enabled, batch_size = _phase_batching_config(args, split)

    def _build_eval_entry_and_job_for_run(run_idx, item_idx, task_item):
        start_time = time.time()
        prepared_problem = prepare_problem(
            args=args,
            task=task,
            task_item=task_item,
            llm=llm,
            embedder=embedder,
            memory=memory if register_problem else None,
            semantic_source=SEMANTIC_SIM_SOURCE,
            split=split,
            register_problem=register_problem,
        )
        retrieved, retrieval_diag = retrieve_lessons_for_context(
            memory=memory,
            prepared_problem=prepared_problem,
            target_k=target_k,
            deterministic=deterministic,
            mark_use=mark_use,
            track_eval=track_eval,
            min_usages=min_usages,
        )
        context = _format_lesson_context_from_objects(retrieved)
        prompt = task.build_solve_prompt(task_item.problem, context)
        eval_temp = args.eval_temperature if args.eval_temperature is not None else args.temperature
        eval_top_p = args.eval_top_p if args.eval_top_p is not None else None
        eval_system_prompt = _resolve_system_prompt(args, task, task_item)
        if eval_system_prompt is None and _supports_system_prompt(args):
            eval_system_prompt = args.eval_system_prompt
        seed = _compute_generation_seed(args.llm_seed, seed_offset, run_idx, item_idx)
        entry = {
            "kind": "solve",
            "item_idx": item_idx,
            "task_item": task_item,
            "start_time": start_time,
            "prepared_problem": prepared_problem,
            "retrieved": retrieved,
            "retrieval_diag": retrieval_diag,
            "context": context,
            "prompt": prompt,
        }
        job = {
            "args": args,
            "task": task,
            "llm": llm,
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "temperature": eval_temp,
            "top_p": eval_top_p,
            "system_prompt": eval_system_prompt,
            "eval_mode": True,
            "seed": seed,
        }
        return entry, job

    # eval-refill-across-runs: ONE continuous refill window across ALL val runs (no barrier
    # between runs, so the server stays busy during the last items of each run). Gated exactly
    # like per-run refill (no memory updates) and
    # additionally on the flag. Per-item seeds are (run_idx, item_idx)-keyed, so
    # window scheduling does not change any request; results are grouped back per run
    # and consumed by the per-run accounting below.
    cross_run_refill_ok = (
        bool(getattr(args, "eval_refill_across_runs", False))
        and num_runs > 1
        and _GENERATION_REFILL
        and batch_enabled
        and not update_utilities
        and not mark_use
    )
    prefetched_by_run: Optional[list[list[tuple[dict[str, Any], Any, Any]]]] = None
    if cross_run_refill_ok:
        _cross_entries: list[dict[str, Any]] = []
        _cross_jobs: list[dict[str, Any]] = []
        for _cross_run_idx in range(num_runs):
            for _cross_item_idx, _cross_task_item in enumerate(split_items):
                entry, job = _build_eval_entry_and_job_for_run(
                    _cross_run_idx, _cross_item_idx, _cross_task_item
                )
                entry["run_idx"] = _cross_run_idx
                _cross_entries.append(entry)
                _cross_jobs.append(job)

        def _cross_pred_target(idx, solve_result):
            return (
                task.parse_answer(solve_result.scored_model_solution),
                _cross_entries[idx]["task_item"].all_valid_outputs,
            )

        prefetched_by_run = [[] for _ in range(num_runs)]
        _cross_started = time.time()
        for idx, solve_result, graded in _refill_results_with_grading(
            task, _cross_pred_target, _cross_jobs, batch_size
        ):
            prefetched_by_run[_cross_entries[idx]["run_idx"]].append(
                (_cross_entries[idx], solve_result, graded)
            )
        print(
            f"  [eval-cross-run-refill] {len(_cross_jobs)} {split} generations "
            f"across {num_runs} runs in one window (conc {batch_size}, "
            f"{time.time() - _cross_started:.0f}s)"
        )

    for run_idx in range(num_runs):
        correct = 0
        total = 0
        verifier_score_sum = 0.0
        run_results = []

        def _build_eval_entry_and_job(item_idx, task_item):
            return _build_eval_entry_and_job_for_run(run_idx, item_idx, task_item)

        def _iter_eval_wave_results():
            # fixed waves, barrier per wave.
            for batch_start in range(0, len(split_items), batch_size):
                batch_items = split_items[batch_start : batch_start + batch_size]
                batch_entries: list[dict[str, Any]] = []
                generation_jobs: list[dict[str, Any]] = []
                for batch_offset, task_item in enumerate(batch_items):
                    entry, job = _build_eval_entry_and_job(batch_start + batch_offset, task_item)
                    batch_entries.append(entry)
                    generation_jobs.append(job)
                solve_results = _run_solve_generation_jobs(
                    generation_jobs,
                    max_workers=batch_size if batch_enabled else 1,
                )
                pregraded = _pregrade_task_predictions(
                    task,
                    [
                        (
                            task.parse_answer(sr.scored_model_solution),
                            e["task_item"].all_valid_outputs,
                        )
                        if sr is not None
                        else None
                        for e, sr in zip(batch_entries, solve_results)
                    ],
                )
                for gi, (entry, solve_result) in enumerate(zip(batch_entries, solve_results)):
                    yield entry, solve_result, (pregraded[gi] if pregraded is not None else None)

        def _iter_eval_refill_results():
            # --generation-refill: one continuous window over the WHOLE eval
            # run (barrier stays BETWEEN runs: this generator covers one
            # run_idx). Safe because this pass makes no memory updates:
            # gated below on (not update_utilities and not mark_use).
            run_entries = []
            run_jobs = []
            for item_idx, task_item in enumerate(split_items):
                entry, job = _build_eval_entry_and_job(item_idx, task_item)
                run_entries.append(entry)
                run_jobs.append(job)

            def _pred_target(idx, solve_result):
                return (
                    task.parse_answer(solve_result.scored_model_solution),
                    run_entries[idx]["task_item"].all_valid_outputs,
                )

            for idx, solve_result, graded in _refill_results_with_grading(
                task, _pred_target, run_jobs, batch_size
            ):
                yield run_entries[idx], solve_result, graded

        _refill_ok = _GENERATION_REFILL and batch_enabled and not update_utilities and not mark_use
        if prefetched_by_run is not None:
            # results already generated in the cross-run window; consume them through
            # the per-run accounting below.
            results_producer = iter(prefetched_by_run[run_idx])
        else:
            results_producer = (
                _iter_eval_refill_results() if _refill_ok else _iter_eval_wave_results()
            )
        for entry, solve_result, pregraded_value in results_producer:
            if entry["kind"] == "failure":
                run_results.append(entry["result_entry"])
                continue

            item_idx = entry["item_idx"]
            task_item = entry["task_item"]
            start_time = entry["start_time"]
            prepared_problem = entry["prepared_problem"]
            retrieved = entry["retrieved"]
            retrieval_diag = entry["retrieval_diag"]
            context = entry["context"]

            if solve_result is None:
                raise RuntimeError(f"API call failed - no {split} solution generated")

            if pregraded_value is not None:
                pred = task.parse_answer(solve_result.scored_model_solution)
                verifier_score, is_correct = pregraded_value
                evaluation_diagnostics = _get_task_evaluation_diagnostics(task)
            else:
                # atomic under the grading lock in pipeline mode (a concurrent
                # snapshot eval shares the task object with train workers);
                # identical sequence otherwise.
                pred, verifier_score, is_correct, evaluation_diagnostics = (
                    _grade_solve_result_with_diagnostics(
                        task, solve_result, task_item.all_valid_outputs
                    )
                )
            reward = _reward_from_metrics(
                args,
                task,
                verifier_score=verifier_score,
                is_correct=is_correct,
            )
            baseline_accuracy = None
            baseline_reward = None
            advantage = None
            applied_advantage = None
            if update_utilities:
                baseline_accuracy = _baseline_for_task(memory, task_item.task_item_id)
                baseline_reward = _reward_baseline_for_task(memory, task_item.task_item_id)
                advantage = reward - baseline_reward
                applied_advantage = advantage
                memory.reward_retrieved(
                    retrieved,
                    is_correct,
                    prepared_problem.problem_id,
                    applied_advantage,
                )
            if is_correct:
                correct += 1
                if track_eval:
                    for lesson in retrieved:
                        lesson.eval_wins += 1
            total += 1
            verifier_score_sum += verifier_score
            result_entry = {
                "problem_id": task_item.task_item_id,
                "problem": task_item.problem,
                **_task_item_metadata_log_fields(task_item),
                "valid_outputs": task_item.all_valid_outputs,
                "prediction": pred,
                "verifier_score": verifier_score,
                "is_correct": is_correct,
                **_task_evaluation_log_fields(evaluation_diagnostics),
                "context": context,
                **solve_result.to_log_dict(),
                **prepared_problem.to_logging_dict(),
                "retrieved_lessons": _serialize_retrieved_lessons(retrieved, retrieval_diag),
                "retrieval_diagnostics": retrieval_diag,
            }
            if update_utilities:
                result_entry.update(
                    {
                        "reward": reward,
                        "advantage": advantage,
                        "applied_advantage": applied_advantage,
                        "baseline_accuracy": baseline_accuracy,
                        "baseline_reward": baseline_reward,
                    }
                )
            run_results.append(result_entry)
            elapsed = time.time() - start_time
            failure_suffix = _format_task_evaluation_failure_suffix(evaluation_diagnostics)
            print(
                f"  {phase_title} run {run_idx + 1}: {task_item.task_item_id} -> "
                f"{'✓' if is_correct else '✗'} ({elapsed:.1f}s)"
                f"{failure_suffix}"
            )
        accuracy = correct / total if total else 0.0
        mean_verifier_score = verifier_score_sum / total if total else 0.0
        all_run_results.append(
            {
                "run": run_idx + 1,
                "accuracy": accuracy,
                "mean_verifier_score": mean_verifier_score,
                "correct": correct,
                "total": total,
                "details": run_results,
            }
        )
        print(
            f"  Run {run_idx + 1} accuracy: {accuracy:.3f} ({correct}/{total}), "
            f"mean verifier score: {mean_verifier_score:.3f}"
        )

    accuracies = [result["accuracy"] for result in all_run_results]
    return float(np.mean(accuracies)), float(np.std(accuracies)), all_run_results


def evaluate_memory_on(
    args,
    task,
    llm,
    memory: LocalizedEvidenceUCBMemory,
    embedder: Embedder,
    K_eval: int,
    *,
    eval_tokens: int,
    min_usages: int = 0,
):
    return _run_memory_passes_on_items(
        args=args,
        task=task,
        llm=llm,
        memory=memory,
        embedder=embedder,
        items=task.eval_data,
        split="eval",
        num_runs=args.val_runs,
        target_k=K_eval,
        max_new_tokens=eval_tokens,
        deterministic=True,
        mark_use=False,
        track_eval=True,
        register_problem=False,
        update_utilities=False,
        min_usages=min_usages,
    )


def _quality_filter_candidate_lessons(
    cands,
    embs,
    max_words_per_lesson,
    reject_writer=None,
    context=None,
    junk_filter=False,
):
    kept = []
    for candidate_index, ((lesson_text, label), emb) in enumerate(zip(cands, embs), start=1):
        label = str(label).strip().lower()
        if label not in {"meta", "specific"}:
            label = "specific"

        ok, reason, detail = accept_lesson_ex(
            lesson_text,
            label,
            max_length=max_words_per_lesson,
            junk_filter=junk_filter,
        )
        if not ok:
            if reject_writer:
                rec = {
                    "stage": "quality",
                    "reason": reason,
                    "detail": detail,
                    "lesson": lesson_text,
                    "label": label,
                    "candidate_index": candidate_index,
                }
                if context:
                    rec.update(context)
                reject_writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue
        kept.append(
            {
                "lesson": lesson_text,
                "label": label,
                "emb": emb,
                "candidate_index": candidate_index,
            }
        )
    return kept


def _semantic_filter_novel_candidates(
    candidates,
    memory: LocalizedEvidenceUCBMemory,
    duplication_threshold,
    reject_writer=None,
    context=None,
):
    kept = []
    for item in candidates:
        lesson_text = item["lesson"]
        label = item["label"]
        emb = item["emb"]
        normalized_lesson_text = _normalize_lesson_text_for_dedupe(lesson_text)
        max_mem_sim = 0.0
        for lesson in memory.lessons:
            if _normalize_lesson_text_for_dedupe(lesson.text) == normalized_lesson_text:
                max_mem_sim = 1.0
                break
            if lesson.emb is None:
                continue
            max_mem_sim = max(max_mem_sim, cosine(lesson.emb, emb))
        if max_mem_sim >= float(duplication_threshold):
            if reject_writer:
                rec = {
                    "stage": "novelty_mem",
                    "reason": "dup_memory",
                    "detail": f"sim={max_mem_sim:.3f} >= thr={duplication_threshold:.2f}",
                    "lesson": lesson_text,
                    "label": label,
                    "candidate_index": item["candidate_index"],
                }
                if context:
                    rec.update(context)
                reject_writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        max_batch_sim = 0.0
        for kept_item in kept:
            if _normalize_lesson_text_for_dedupe(kept_item["lesson"]) == normalized_lesson_text:
                max_batch_sim = 1.0
                break
            max_batch_sim = max(max_batch_sim, cosine(kept_item["emb"], emb))
        if max_batch_sim >= float(duplication_threshold):
            if reject_writer:
                rec = {
                    "stage": "novelty_batch",
                    "reason": "dup_batch",
                    "detail": f"sim={max_batch_sim:.3f} >= thr={duplication_threshold:.2f}",
                    "lesson": lesson_text,
                    "label": label,
                    "candidate_index": item["candidate_index"],
                }
                if context:
                    rec.update(context)
                reject_writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            continue

        kept.append(item)
    return kept


def prepare_problem(
    *,
    args,
    task: SingleTurnTask,
    task_item: TaskItem,
    llm,
    embedder: Embedder,
    memory: Optional[LocalizedEvidenceUCBMemory],
    semantic_source: str,
    split: str,
    register_problem: bool,
) -> PreparedProblem:
    del args, llm
    full_problem_text, instance_problem_text = build_problem_texts_for_similarity(
        task, task_item.problem
    )
    similarity_text = select_similarity_text(
        semantic_source,
        full_problem_text,
        instance_problem_text,
    )
    similarity_emb = embedder.encode_problem(similarity_text)

    if register_problem and memory is not None:
        problem_lookup_key = getattr(task_item, "task_item_id", None)
        problem_id = memory._get_or_create_problem_id(
            similarity_text,
            similarity_emb,
            problem_instance_text=instance_problem_text,
            problem_lookup_key=problem_lookup_key,
            source_split=split if split == "train" else None,
        )
    else:
        problem_id = task_item.task_item_id

    return PreparedProblem(
        full_problem_text=full_problem_text,
        instance_problem_text=instance_problem_text,
        similarity_text=similarity_text,
        similarity_emb=similarity_emb,
        problem_id=problem_id,
        similarity_object_type="prompt",
    )


# Set from --grade-concurrency / --generation-refill in parse_runner_args(). See the
# argparse help for when to enable each.
_GRADE_CONCURRENCY = 1
_GENERATION_REFILL = False

# ---------------------------------------------------------------------------
# Concurrency primitives of the training pipeline.
#
# Locking model:
# - _PIPELINE_STATE_LOCK (RLock): every read/write of shared algorithm state —
#   memory (retrieval side effects, reward_retrieved, lesson adds, novelty
#   scans, Problems registry), past_attempts deque, problem accuracy/reward
#   stats, and the rollout counter. Held only for CPU-fast sections; never
#   held across a generation request.
# - _PIPELINE_GRADING_LOCK: makes (parse -> score -> read task diagnostics)
#   atomic for tasks that are NOT parallel-grading eligible (stateful
#   verifier diagnostics). Parallel-eligible tasks (supports_parallel_grading)
#   keep their lock-free pools.
# - _FILE_APPEND_LOCKS: one lock per artifact file; JSONL records from
#   concurrent episodes must never interleave mid-line (records here carry
#   full 32k-token texts, far beyond any atomic-write size).
# - _PIPELINE_GEN_SEMAPHORE: caps TRAIN-phase generations in flight
#   (solve + reflection + admission share --num-train-batch-calls slots).
#   Eval generations (job["eval_mode"]=True) bypass it: eval keeps its own
#   --num-eval-batch-calls window so a concurrent snapshot eval cannot
#   starve — or be starved by — the train pipeline.
# ---------------------------------------------------------------------------
_PIPELINE_GEN_SEMAPHORE: Optional["threading.BoundedSemaphore"] = None
_PIPELINE_STATE_LOCK = threading.RLock()
_PIPELINE_GRADING_LOCK = threading.Lock()
_FILE_APPEND_LOCKS: dict[str, "threading.Lock"] = {}
_FILE_APPEND_LOCKS_GUARD = threading.Lock()


def _file_append_lock(path) -> "threading.Lock":
    key = str(path)
    with _FILE_APPEND_LOCKS_GUARD:
        lock = _FILE_APPEND_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _FILE_APPEND_LOCKS[key] = lock
        return lock


def _train_gen_slot(job: Optional[dict] = None):
    """Server-pressure slot for train-phase generations.

    Eval-mode jobs bypass the semaphore (they are budgeted by the eval
    window); everything else (solve/reflection/admission) shares the
    --num-train-batch-calls slots so admission bursts cannot push total
    train-side in-flight above the configured cap.
    """
    if _PIPELINE_GEN_SEMAPHORE is not None and not (job or {}).get("eval_mode"):
        return _PIPELINE_GEN_SEMAPHORE
    return contextlib.nullcontext()


def _grading_atomicity_lock(task) -> "contextlib.AbstractContextManager":
    if not _parallel_grading_eligible(task):
        return _PIPELINE_GRADING_LOCK
    return contextlib.nullcontext()


def _grade_solve_result_with_diagnostics(task, solve_result, valid_outputs):
    """parse -> score -> diagnostics as one atomic unit (see _PIPELINE_GRADING_LOCK)."""
    with _grading_atomicity_lock(task):
        pred = task.parse_answer(solve_result.scored_model_solution)
        verifier_score, is_correct = _score_task_prediction(task, pred, valid_outputs)
        evaluation_diagnostics = _get_task_evaluation_diagnostics(task)
    return pred, verifier_score, is_correct, evaluation_diagnostics


_EMBED_PREFETCH = None  # set in main() when --embed-workers > 0


class _EmbedPrefetcher:
    """Opt-in background embedding of finished solutions (--embed-workers).

    Without it, the refill consumer embeds each solution on the CPU before pulling
    the next result, which limits the number of requests in flight. Prefetching
    starts the embed the moment a generation completes at the refill choke
    point; consumers call get() which waits only if that text's embed is still
    running. Keyed by the exact text (no hash collisions); futures are popped
    on get(), so the map stays bounded by the in-flight window. Off by default
    (get() then makes the inline call).
    """

    def __init__(self, embedder, workers):
        import threading as _th

        self._pool = ThreadPoolExecutor(max_workers=int(workers))
        self._embedder = embedder
        self._futures = {}
        self._lock = _th.Lock()

    def prefetch(self, text):
        text = _embed_input_text(text)
        if not text:
            return
        with self._lock:
            if text not in self._futures:
                self._futures[text] = self._pool.submit(self._embedder.encode_lesson, text)

    def get(self, embedder, text):
        text = _embed_input_text(text)
        with self._lock:
            fut = self._futures.pop(text, None)
        if fut is not None:
            return fut.result()
        return embedder.encode_lesson(text)


# embed-max-tokens: character-level cap (~4 chars/token) on text fed to SOLUTION
# embedding. 0 = no cap (full text).
_EMBED_MAX_CHARS = 0


def _embed_input_text(text):
    if _EMBED_MAX_CHARS > 0 and text and len(text) > _EMBED_MAX_CHARS:
        return text[:_EMBED_MAX_CHARS]
    return text


def _encode_solution(embedder, text):
    """All solution-embedding goes through here; prefetch-aware when enabled."""
    if _EMBED_PREFETCH is not None:
        return _EMBED_PREFETCH.get(embedder, text)
    return embedder.encode_lesson(_embed_input_text(text))


def _refill_generation_results(generation_jobs, max_inflight):
    """Run generation jobs through a bounded continuous-refill window.

    Yields (job_idx, solve_result) in COMPLETION order. At most max_inflight
    requests are in flight at any instant (same server pressure as the wave
    path); the moment any request finishes, the next queued job takes its
    slot. Each job is identical to what _run_solve_generation_jobs would send
    (same prompt/seed/params).
    """
    from concurrent.futures import FIRST_COMPLETED, wait as _futures_wait

    n = len(generation_jobs)
    if n == 0:
        return
    max_inflight = max(1, min(int(max_inflight), n))
    with ThreadPoolExecutor(max_workers=max_inflight) as executor:
        next_idx = 0
        in_flight: dict = {}
        while next_idx < n and len(in_flight) < max_inflight:
            in_flight[executor.submit(_run_generation_job, generation_jobs[next_idx])] = next_idx
            next_idx += 1
        while in_flight:
            done, _ = _futures_wait(list(in_flight), return_when=FIRST_COMPLETED)
            for fut in done:
                idx = in_flight.pop(fut)
                res = fut.result()
                if _EMBED_PREFETCH is not None and res is not None:
                    sol = getattr(res, "model_solution", None)
                    if sol:
                        _EMBED_PREFETCH.prefetch(sol)
                yield idx, res
                if next_idx < n:
                    in_flight[executor.submit(_run_generation_job, generation_jobs[next_idx])] = (
                        next_idx
                    )
                    next_idx += 1


def _refill_results_with_grading(task, pred_target_fn, generation_jobs, max_inflight):
    """Continuous-refill generation with grading overlapped on a side pool.

    Yields (job_idx, solve_result, graded) in completion order, where graded
    is (verifier_score, is_correct) when --grade-concurrency>1 AND the task is
    parallel-grading eligible, else None (the caller then grades serially in
    its serial path). pred_target_fn(idx,
    solve_result) -> (pred, target) supplies the grading inputs; any grading
    exception degrades to graded=None so the caller's serial path re-grades.
    """
    use_pool = _GRADE_CONCURRENCY > 1 and _parallel_grading_eligible(task)
    if not use_pool:
        for idx, res in _refill_generation_results(generation_jobs, max_inflight):
            yield idx, res, None
        return

    import queue as _queue_mod

    out: "_queue_mod.Queue" = _queue_mod.Queue()

    def _grade_one(idx, res):
        graded = None
        if res is not None:
            try:
                pair = pred_target_fn(idx, res)
                if pair is not None:
                    graded = _score_task_prediction(task, pair[0], pair[1])
            except Exception:
                graded = None
        out.put((idx, res, graded))

    emitted = 0
    submitted = 0
    with ThreadPoolExecutor(max_workers=_GRADE_CONCURRENCY) as grade_pool:
        for idx, res in _refill_generation_results(generation_jobs, max_inflight):
            grade_pool.submit(_grade_one, idx, res)
            submitted += 1
            while not out.empty():
                yield out.get()
                emitted += 1
        while emitted < submitted:
            yield out.get()
            emitted += 1


def _parallel_grading_eligible(task: SingleTurnTask) -> bool:
    """Tasks safe to grade concurrently: the verifier must be stateless. A task opts in by
    declaring `supports_parallel_grading = True`."""
    return bool(getattr(task, "supports_parallel_grading", False))


def _score_task_prediction(
    task: SingleTurnTask,
    pred: str,
    target: Any,
) -> tuple[float, bool]:
    verifier_score = float(task.score_prediction(pred, target))
    is_correct = bool(task.evaluate(pred, target))
    return verifier_score, is_correct


def _pregrade_task_predictions(
    task: SingleTurnTask,
    pred_target_pairs: list[Optional[tuple[str, Any]]],
) -> Optional[list[Optional[tuple[float, bool]]]]:
    """Grade a completed generation wave concurrently, preserving input order.

    Returns None (caller keeps the serial path) unless --grade-concurrency > 1
    AND the task is parallel-grading eligible. Entries that are None (failed
    generations) come back as None and are handled by the caller. Input order is
    preserved, so records and memory updates equal those of the serial path.
    """
    if len(pred_target_pairs) < 2:
        return None
    if _GRADE_CONCURRENCY <= 1:
        return None
    if not _parallel_grading_eligible(task):
        return None

    def _grade_one(pair: Optional[tuple[str, Any]]) -> Optional[tuple[float, bool]]:
        if pair is None:
            return None
        pred, target = pair
        return _score_task_prediction(task, pred, target)

    workers = min(_GRADE_CONCURRENCY, len(pred_target_pairs))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_grade_one, pred_target_pairs))


def _get_task_evaluation_diagnostics(task: SingleTurnTask) -> Optional[dict[str, Any]]:
    getter = getattr(task, "get_last_evaluation_diagnostics", None)
    if not callable(getter):
        return None
    try:
        diagnostics = getter()
    except Exception:
        return None
    return diagnostics if isinstance(diagnostics, dict) else None


def _task_evaluation_log_fields(
    diagnostics: Optional[dict[str, Any]],
) -> dict[str, Any]:
    if not diagnostics:
        return {}
    return {
        "evaluation_status": diagnostics.get("status"),
        "evaluation_blame": diagnostics.get("blame"),
        "evaluation_stage": diagnostics.get("stage"),
        "evaluation_exception_type": diagnostics.get("exception_type"),
        "evaluation_exception_message": diagnostics.get("exception_message"),
    }


def _format_task_evaluation_failure_suffix(
    diagnostics: Optional[dict[str, Any]],
) -> str:
    if not diagnostics or diagnostics.get("is_correct", False):
        return ""

    blame = diagnostics.get("blame")
    status = diagnostics.get("status")
    exception_type = diagnostics.get("exception_type")
    exception_message = diagnostics.get("exception_message")

    label_parts = [str(part) for part in (blame, status) if part]
    label = ":".join(label_parts)
    if exception_type:
        label = f"{label}/{exception_type}" if label else str(exception_type)
    if exception_message:
        return f" - {label}: {exception_message}" if label else f" - {exception_message}"
    return f" - {label}" if label else ""


def _run_mean_verifier_score(run_result: dict[str, Any]) -> float:
    details = run_result.get("details", []) or []
    if not details:
        return 0.0
    return float(sum(float(item.get("verifier_score", 0.0)) for item in details) / len(details))


def _summarize_mean_verifier_scores(
    run_results: Sequence[dict[str, Any]],
) -> tuple[float, float, list[float]]:
    mean_scores = [_run_mean_verifier_score(run_result) for run_result in run_results]
    if not mean_scores:
        return 0.0, 0.0, []
    return float(np.mean(mean_scores)), float(np.std(mean_scores)), mean_scores


def _append_jsonl_record(path: Path, record: dict[str, Any]) -> None:
    # per-file lock: prevents interleaved partial lines under concurrent episodes.
    with _file_append_lock(path):
        with open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _validation_summary_label(value: Any) -> str:
    if value is None:
        return "null"
    text = str(value).strip()
    return text if text else "empty"


def _summarize_validation_attempt_diagnostics(
    run_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    primary_finish_reason_counts: Counter[str] = Counter()
    prediction_source_counts: Counter[str] = Counter()
    total_attempt_count = 0
    missing_usable_answer_count = 0

    for run_result in run_results:
        details = run_result.get("details", []) or []
        for detail in details:
            total_attempt_count += 1
            primary_finish_reason = detail.get("primary_finish_reason")
            prediction_source = detail.get("prediction_source")
            primary_finish_reason_counts[_validation_summary_label(primary_finish_reason)] += 1
            prediction_source_counts[_validation_summary_label(prediction_source)] += 1
            if not str(detail.get("prediction") or "").strip():
                missing_usable_answer_count += 1

    return {
        "total_attempt_count": total_attempt_count,
        "primary_finish_reason_counts": dict(primary_finish_reason_counts),
        "prediction_source_counts": dict(prediction_source_counts),
        "primary_length_count": int(primary_finish_reason_counts.get("length", 0)),
        "missing_usable_answer_count": missing_usable_answer_count,
        "missing_usable_answer_rate": (
            float(missing_usable_answer_count) / float(total_attempt_count)
            if total_attempt_count > 0
            else None
        ),
    }


def _build_validation_summary_record(validation_record: dict[str, Any]) -> dict[str, Any]:
    summary_record = {
        "episode": validation_record["episode"],
        "val_acc_with_mem": validation_record["val_acc_with_mem"],
        "val_std_with_mem": validation_record["val_std_with_mem"],
        "individual_run_accuracies": list(validation_record.get("individual_run_accuracies", [])),
        "timestamp": validation_record["timestamp"],
        "memory_size": validation_record["memory_size"],
    }
    if "rollout" in validation_record:
        summary_record["rollout"] = validation_record["rollout"]
    if "val_runs" in validation_record:
        summary_record["val_runs"] = validation_record["val_runs"]
    if "note" in validation_record:
        summary_record["note"] = validation_record["note"]
    summary_record.update(
        _summarize_validation_attempt_diagnostics(validation_record.get("detailed_results", []))
    )
    return summary_record


def _log_validation_results(
    *,
    validation_file: Path,
    validation_summary_file: Path,
    episode: int,
    rollout: Optional[int],
    val_acc: float,
    val_std: float,
    val_mean_score: float,
    val_score_std: float,
    val_runs: int,
    detailed_results: Sequence[dict[str, Any]],
    val_run_scores: Sequence[float],
    memory_size: int,
    note: Optional[str] = None,
) -> None:
    validation_record = {
        "episode": episode,
        "rollout": rollout,
        "val_acc_with_mem": val_acc,
        "val_std_with_mem": val_std,
        "val_mean_verifier_score": val_mean_score,
        "val_verifier_score_std": val_score_std,
        "val_runs": val_runs,
        "individual_run_accuracies": [result["accuracy"] for result in detailed_results],
        "individual_run_mean_verifier_scores": list(val_run_scores),
        "detailed_results": list(detailed_results),
        "timestamp": time.time(),
        "memory_size": memory_size,
    }
    if note is not None:
        validation_record["note"] = note
    _append_jsonl_record(validation_file, validation_record)
    _append_jsonl_record(
        validation_summary_file,
        _build_validation_summary_record(validation_record),
    )


def _prepare_training_attempt_execution(
    *,
    args,
    task: SingleTurnTask,
    llm,
    memory: LocalizedEvidenceUCBMemory,
    embedder: Embedder,
    task_item: TaskItem,
    prepared_problem: PreparedProblem,
    attempt_idx: int,
    episode: int,
    advantage_baseline_accuracy: float,
    fixed_baseline_accuracy: float,
    advantage_baseline_reward: float,
    fixed_baseline_reward: float,
    advantage_baseline_metric: str,
    advantage_baseline_type: str,
) -> dict[str, Any]:
    retrieved, retrieval_diag = retrieve_lessons_for_context(
        memory=memory,
        prepared_problem=prepared_problem,
        target_k=args.K_train,
        deterministic=False,
        mark_use=True,
        track_eval=False,
    )
    context = _format_lesson_context_from_objects(retrieved)
    prompt = task.build_solve_prompt(task_item.problem, context)
    solve_temp = args.solve_temperature if args.solve_temperature is not None else args.temperature
    solve_top_p = args.solve_top_p if args.solve_top_p is not None else None
    solve_system_prompt = _resolve_system_prompt(args, task, task_item)
    if solve_system_prompt is None and _supports_system_prompt(args):
        solve_system_prompt = args.solve_system_prompt
    seed = _compute_generation_seed(args.llm_seed, 3000, episode, attempt_idx)
    generation_job = {
        "args": args,
        "task": task,
        "llm": llm,
        "prompt": prompt,
        "max_new_tokens": args.solve_tokens,
        "temperature": solve_temp,
        "top_p": solve_top_p,
        "system_prompt": solve_system_prompt,
        "eval_mode": False,
        "seed": seed,
    }
    return {
        "attempt_idx": attempt_idx,
        "task_item": task_item,
        "prepared_problem": prepared_problem,
        "retrieved": retrieved,
        "retrieval_diag": retrieval_diag,
        "prompt": prompt,
        "generation_job": generation_job,
        "advantage_baseline_accuracy": advantage_baseline_accuracy,
        "fixed_baseline_accuracy": fixed_baseline_accuracy,
        "advantage_baseline_reward": advantage_baseline_reward,
        "fixed_baseline_reward": fixed_baseline_reward,
        "advantage_baseline_metric": advantage_baseline_metric,
        "advantage_baseline_type": advantage_baseline_type,
        "context": context,
    }


def _finish_training_attempt_execution(
    *,
    args,
    task: SingleTurnTask,
    memory: LocalizedEvidenceUCBMemory,
    embedder: Embedder,
    task_item: TaskItem,
    prepared_problem: PreparedProblem,
    attempt_idx: int,
    episode: int,
    past_attempts: deque,
    past_attempts_file: Path,
    solve_result: SolveGenerationResult,
    retrieved: Sequence[Lesson],
    retrieval_diag: Sequence[dict[str, Any]],
    prompt: str,
    context: Optional[str],
    advantage_baseline_accuracy: float,
    fixed_baseline_accuracy: float,
    advantage_baseline_reward: float,
    fixed_baseline_reward: float,
    advantage_baseline_metric: str,
    advantage_baseline_type: str,
    pregraded: Optional[tuple[Any, float, bool, Optional[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    # pregraded=(pred, verifier_score, is_correct, evaluation_diagnostics) lets pipeline
    # workers grade OUTSIDE the shared state lock (grading can be slow, e.g. code
    # execution); with None the grading runs inline.
    if pregraded is not None:
        pred, verifier_score, is_correct, evaluation_diagnostics = pregraded
    else:
        pred = task.parse_answer(solve_result.scored_model_solution)
        verifier_score, is_correct = _score_task_prediction(
            task,
            pred,
            task_item.all_valid_outputs,
        )
        evaluation_diagnostics = _get_task_evaluation_diagnostics(task)
    reward = _reward_from_metrics(
        args,
        task,
        verifier_score=verifier_score,
        is_correct=is_correct,
    )
    advantage = reward - advantage_baseline_reward
    applied_advantage = advantage
    memory.reward_retrieved(retrieved, is_correct, prepared_problem.problem_id, applied_advantage)

    solution_emb = _to_vec(_encode_solution(embedder, solve_result.model_solution))
    attempt = {
        "attempt_idx": attempt_idx,
        "task_item_id": task_item.task_item_id,
        "problem": task_item.problem,
        **_task_item_metadata_log_fields(task_item),
        "problem_full_text": prepared_problem.full_problem_text,
        "problem_instance_text": prepared_problem.instance_problem_text,
        "semantic_problem_text": prepared_problem.semantic_problem_text,
        "problem_id": prepared_problem.problem_id,
        "valid_outputs": task_item.all_valid_outputs,
        "prediction": pred,
        "verifier_score": verifier_score,
        "correct": is_correct,
        **_task_evaluation_log_fields(evaluation_diagnostics),
        "reward": reward,
        "advantage": advantage,
        "applied_advantage": applied_advantage,
        "baseline_accuracy": advantage_baseline_accuracy,
        "fixed_baseline_accuracy": fixed_baseline_accuracy,
        "advantage_baseline_accuracy": advantage_baseline_accuracy,
        "baseline_reward": advantage_baseline_reward,
        "fixed_baseline_reward": fixed_baseline_reward,
        "advantage_baseline_reward": advantage_baseline_reward,
        "advantage_baseline_metric": advantage_baseline_metric,
        "advantage_baseline_type": advantage_baseline_type,
        "context": context,
        **solve_result.to_log_dict(),
        "retrieved_lessons": _serialize_retrieved_lessons(retrieved, retrieval_diag),
        "retrieval_diagnostics": retrieval_diag,
        "prompt": prompt,
        **prepared_problem.to_logging_dict(),
    }

    persisted_attempt = {
        "episode": episode,
        "attempt_idx": attempt_idx,
        "task_item_id": task_item.task_item_id,
        "embedding": _to_vec(prepared_problem.semantic_problem_emb).tolist(),
        "problem": task_item.problem,
        **_task_item_metadata_log_fields(task_item),
        "problem_full_text": prepared_problem.full_problem_text,
        "problem_instance_text": prepared_problem.instance_problem_text,
        "semantic_problem_text": prepared_problem.semantic_problem_text,
        "problem_id": prepared_problem.problem_id,
        "valid_outputs": task_item.all_valid_outputs,
        **solve_result.to_log_dict(),
        "solution_embedding": solution_emb.tolist() if solution_emb is not None else None,
        "prediction": pred,
        "verifier_score": verifier_score,
        "correct": is_correct,
        **_task_evaluation_log_fields(evaluation_diagnostics),
        "reward": reward,
        "advantage": advantage,
        "applied_advantage": applied_advantage,
        "baseline_accuracy": advantage_baseline_accuracy,
        "fixed_baseline_accuracy": fixed_baseline_accuracy,
        "advantage_baseline_accuracy": advantage_baseline_accuracy,
        "baseline_reward": advantage_baseline_reward,
        "fixed_baseline_reward": fixed_baseline_reward,
        "advantage_baseline_reward": advantage_baseline_reward,
        "advantage_baseline_metric": advantage_baseline_metric,
        "advantage_baseline_type": advantage_baseline_type,
        "prompt": prompt,
        "retrieval_diagnostics": retrieval_diag,
        "retrieved_lessons": _serialize_retrieved_lessons(retrieved, retrieval_diag),
        **prepared_problem.to_logging_dict(),
    }
    if is_correct:
        _append_past_attempt_record(past_attempts, past_attempts_file, persisted_attempt)
    return attempt


def _build_training_episode_log(
    *,
    args,
    task_item: TaskItem,
    episode: int,
    rollout_count_before_episode: int,
    advantage_baseline_accuracy: float,
    fixed_baseline_accuracy: float,
    advantage_baseline_reward: float,
    fixed_baseline_reward: float,
    advantage_baseline_metric: str,
    advantage_baseline_type: str,
    problem_sampling_diag: Optional[dict[str, Any]],
    problem_accuracy_snapshot: dict[str, float],
    problem_reward_snapshot: dict[str, float],
) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    return {
        "episode": episode,
        "algorithm_version": ALGORITHM_VERSION,
        "rollout_count_before_episode": rollout_count_before_episode,
        "rollout_count_start": rollout_count_before_episode,
        "rollout_count_end": rollout_count_before_episode,
        "cumulative_rollout_count": rollout_count_before_episode,
        "solve_rollout_count": 0,
        "admission_rollout_count": 0,
        "total_rollout_count": 0,
        "problem_id": task_item.task_item_id,
        "problem": task_item.problem,
        "valid_outputs": task_item.all_valid_outputs,
        "baseline_accuracy": advantage_baseline_accuracy,
        "fixed_baseline_accuracy": fixed_baseline_accuracy,
        "advantage_baseline_accuracy": advantage_baseline_accuracy,
        "baseline_reward": advantage_baseline_reward,
        "fixed_baseline_reward": fixed_baseline_reward,
        "advantage_baseline_reward": advantage_baseline_reward,
        "advantage_baseline_metric": advantage_baseline_metric,
        "advantage_baseline_type": advantage_baseline_type,
        "max_attempts_per_problem": TRAIN_ATTEMPTS_PER_PROBLEM,
        "lesson_admission_trials": args.lesson_admission_trials,
        "admission_mode": "individual",
        "attempts": attempts,
        "reflection_generated": False,
        "reflection_parent_problem_ids": [],
        "contrast_source": None,
        "historical_fallback_problem_relation": None,
        "admission_attempted": False,
        "admission_success_rate": None,
        "admission_accepted": False,
        "admission_trials_log": [],
        "individual_admission_results": [],
        "lessons_parsed": 0,
        "lessons_after_filter": 0,
        "lessons_added": 0,
        "similarity_object_type": "prompt",
        "active_similarity_text": None,
        "problem_sampling_mode": (
            problem_sampling_diag["sampling_mode"]
            if problem_sampling_diag is not None
            else "uniform_epoch_shuffle"
        ),
        "problem_sampling_uniform_mix": (
            problem_sampling_diag["uniform_mix"] if problem_sampling_diag is not None else None
        ),
        "problem_sampling_probability": (
            problem_sampling_diag["sampling_probability"]
            if problem_sampling_diag is not None
            else None
        ),
        "problem_sampling_weight": (
            problem_sampling_diag["sampling_weight"] if problem_sampling_diag is not None else None
        ),
        "problem_sampling_empirical_accuracy": (
            problem_sampling_diag["empirical_accuracy"]
            if problem_sampling_diag is not None
            else None
        ),
        "problem_sampling_total_attempts": (
            problem_sampling_diag["total_attempts"] if problem_sampling_diag is not None else None
        ),
        "problem_sampling_total_correct": (
            problem_sampling_diag["total_correct"] if problem_sampling_diag is not None else None
        ),
        "problem_sampling_baseline_attempts": (
            problem_sampling_diag["baseline_attempts"]
            if problem_sampling_diag is not None
            else None
        ),
        "problem_sampling_baseline_correct": (
            problem_sampling_diag["baseline_correct"] if problem_sampling_diag is not None else None
        ),
        "problem_sampling_episodic_attempts": (
            problem_sampling_diag["episodic_attempts"]
            if problem_sampling_diag is not None
            else None
        ),
        "problem_sampling_episodic_correct": (
            problem_sampling_diag["episodic_correct"] if problem_sampling_diag is not None else None
        ),
        "advantage_baseline_total_attempts": problem_accuracy_snapshot["total_attempts"],
        "advantage_baseline_total_correct": problem_accuracy_snapshot["total_correct"],
        "advantage_baseline_baseline_attempts": problem_accuracy_snapshot["baseline_attempts"],
        "advantage_baseline_baseline_correct": problem_accuracy_snapshot["baseline_correct"],
        "advantage_baseline_episodic_attempts": problem_accuracy_snapshot["episodic_attempts"],
        "advantage_baseline_episodic_correct": problem_accuracy_snapshot["episodic_correct"],
        "advantage_baseline_total_reward_sum": problem_reward_snapshot["total_reward_sum"],
        "advantage_baseline_baseline_reward_sum": problem_reward_snapshot["baseline_reward_sum"],
        "advantage_baseline_episodic_reward_sum": problem_reward_snapshot["episodic_reward_sum"],
    }


def _progress_period_crossed(
    previous_value: int,
    current_value: int,
    period: int,
) -> bool:
    if period <= 0 or current_value <= previous_value:
        return False
    return (previous_value // period) < (current_value // period)


def _finish_training_episode_postprocess(
    *,
    task_item: TaskItem,
    attempts: Sequence[dict[str, Any]],
    episode: int,
    episode_log: dict[str, Any],
    outputs_file: Path,
    problem_accuracy_stats: Optional[dict[str, dict[str, int]]],
    problem_reward_stats: Optional[dict[str, dict[str, float]]],
    episode_start_time: float,
    reflections_added: int,
) -> dict[str, Any]:
    if problem_accuracy_stats is not None:
        _update_problem_accuracy_stats(
            problem_accuracy_stats,
            task_item.task_item_id,
            attempts,
        )
    if problem_reward_stats is not None:
        _update_problem_reward_stats(
            problem_reward_stats,
            task_item.task_item_id,
            attempts,
        )

    solve_rollout_count = len(attempts)
    admission_rollout_count = int(episode_log.get("admission_rollout_count", 0))
    episode_rollout_count = solve_rollout_count + admission_rollout_count
    rollout_count_before_episode = int(episode_log.get("rollout_count_before_episode", 0))
    episode_log["solve_rollout_count"] = solve_rollout_count
    episode_log["admission_rollout_count"] = admission_rollout_count
    episode_log["total_rollout_count"] = episode_rollout_count
    episode_log["rollout_count_start"] = (
        rollout_count_before_episode + 1
        if episode_rollout_count > 0
        else rollout_count_before_episode
    )
    episode_log["rollout_count_end"] = rollout_count_before_episode + episode_rollout_count
    episode_log["cumulative_rollout_count"] = episode_log["rollout_count_end"]
    episode_log["total_attempts_used"] = len(attempts)
    with _file_append_lock(outputs_file):
        with open(outputs_file, "a") as f:
            f.write(json.dumps(episode_log, ensure_ascii=False) + "\n")

    episode_elapsed = time.time() - episode_start_time
    print(f"Episode {episode} completed in {episode_elapsed:.1f}s")
    return {
        "episode_elapsed": episode_elapsed,
        "episode_rollout_count": episode_rollout_count,
        "reflections_added": reflections_added,
    }


def _reflection_problem_prompt(args, task: SingleTurnTask, attempt: dict[str, Any]) -> str:
    if args.include_past_lessons_in_reflection:
        return attempt.get("prompt") or task.build_solve_prompt(attempt["problem"], None)
    problem_text = attempt.get("problem")
    if problem_text is None:
        return attempt.get("prompt", "")
    return task.build_solve_prompt(problem_text, None)


def _run_reflection_generation_call(
    *,
    args,
    llm,
    prompt: str,
    episode: int,
    seed_namespace: int,
    failure_message: str,
    generation_attempt_idx: int = 0,
) -> str:
    reflection_temp = (
        args.reflection_temperature if args.reflection_temperature is not None else args.temperature
    )
    reflection_top_p = args.reflection_top_p if args.reflection_top_p is not None else None
    if generation_attempt_idx:
        seed = _compute_generation_seed(
            args.llm_seed, seed_namespace, episode, generation_attempt_idx
        )
    else:
        seed = _compute_generation_seed(args.llm_seed, seed_namespace, episode)
    call_kwargs = _build_answer_call_kwargs(
        prompt=prompt,
        max_new_tokens=args.reflection_tokens,
        temperature=reflection_temp,
        top_p=reflection_top_p,
        system_prompt=(args.reflection_system_prompt if _supports_system_prompt(args) else None),
        seed=seed,
    )
    # pin the REFLECTION reasoning effort via the chat template. Per-call extra_body
    # overrides the client-level SGLANG_CHAT_TEMPLATE_REASONING_EFFORT default for
    # reflection generations only. Unset (default ""): the client-level value applies.
    if getattr(args, "reflection_reasoning_effort", ""):
        call_kwargs["extra_body"] = {
            "chat_template_kwargs": {"reasoning_effort": args.reflection_reasoning_effort}
        }
    # reflection bypasses _run_generation_job, so it takes its train-phase slot here.
    with _train_gen_slot():
        out = _call_api_with_phase_retries(
            args,
            llm.generate,
            phase="train",
            max_retries=args.api_retries,
            retry_delay=DEFAULT_API_RETRY_DELAY_SECONDS,
            **call_kwargs,
        )
    if out is None:
        raise RuntimeError(failure_message)
    return out


def generate_contrastive_reflection(
    *,
    args,
    task: SingleTurnTask,
    llm,
    wrong_attempt: dict[str, Any],
    right_attempt: dict[str, Any],
    episode: int,
) -> str:
    wrong_prompt = _reflection_problem_prompt(args, task, wrong_attempt)
    right_prompt = _reflection_problem_prompt(args, task, right_attempt)
    prompt = task.build_contrast_prompt(
        wrong_prompt,
        wrong_attempt["model_solution"],
        right_prompt,
        right_attempt["model_solution"],
        categorize=True,
        num_lessons=args.num_lessons_per_reflection,
        max_words=args.max_words_per_lesson,
    )
    return _run_reflection_generation_call(
        args=args,
        llm=llm,
        prompt=prompt,
        episode=episode,
        seed_namespace=4000,
        failure_message="API call failed - no reflection generated",
    )


def _apply_training_reflection_context_to_episode_log(
    *,
    episode_log: dict[str, Any],
    reflection_context: dict[str, Any],
) -> None:
    episode_log["contrast_source"] = reflection_context["contrast_source"]
    episode_log["historical_fallback_problem_relation"] = reflection_context[
        "historical_fallback_problem_relation"
    ]


def _execute_training_reflection_generation(
    *,
    args,
    task: SingleTurnTask,
    llm,
    reflection_context: dict[str, Any],
    episode: int,
) -> dict[str, Any]:
    context = reflection_context
    wrong_attempt = context["wrong_attempt"]
    right_attempt = context["right_attempt"]

    if wrong_attempt is None or right_attempt is None:
        return {
            "reflection_context": context,
            "reflection_out": None,
            "reflection_error": None,
        }

    try:
        reflection_out = generate_contrastive_reflection(
            args=args,
            task=task,
            llm=llm,
            wrong_attempt=wrong_attempt,
            right_attempt=right_attempt,
            episode=episode,
        )
    except Exception as exc:
        return {
            "reflection_context": context,
            "reflection_out": None,
            "reflection_error": str(exc),
        }

    return {
        "reflection_context": context,
        "reflection_out": reflection_out,
        "reflection_error": None,
    }


def _select_training_reflection_context(
    *,
    prepared_problem: PreparedProblem,
    attempts: Sequence[dict[str, Any]],
    past_attempts: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    result = {
        "contrast_source": None,
        "wrong_attempt": None,
        "right_attempt": None,
        "contrast_metadata": None,
        "historical_fallback_problem_relation": None,
    }

    correct_attempt = next((attempt for attempt in attempts if attempt["correct"]), None)
    incorrect_attempt = next((attempt for attempt in attempts if not attempt["correct"]), None)
    if correct_attempt is not None and incorrect_attempt is not None:
        result.update(
            {
                "contrast_source": "within_problem",
                "wrong_attempt": incorrect_attempt,
                "right_attempt": correct_attempt,
                "contrast_metadata": {"match_mode": "within_problem"},
            }
        )
        return result

    latest_incorrect = next(
        (attempt for attempt in reversed(attempts) if not attempt["correct"]), None
    )
    if latest_incorrect is None:
        return result

    fallback_correct, fallback_meta = find_historical_correct_fallback(
        current_problem_emb=prepared_problem.semantic_problem_emb,
        current_incorrect_attempt=latest_incorrect,
        past_attempts=past_attempts,
    )
    if fallback_correct is not None:
        fallback_relation = (fallback_meta or {}).get("problem_relation")
        result.update(
            {
                "contrast_source": "historical_fallback",
                "wrong_attempt": latest_incorrect,
                "right_attempt": fallback_correct,
                "contrast_metadata": fallback_meta,
                "historical_fallback_problem_relation": fallback_relation,
            }
        )
        return result

    return result


def _write_training_reflection_record(
    *,
    task_item: TaskItem,
    episode: int,
    episode_log: dict[str, Any],
    reflection_out: str,
    reflection_pair_meta: Optional[dict[str, Any]],
    reflection_parent_problem_ids: Sequence[str],
    wrong_attempt: dict[str, Any],
    right_attempt: Optional[dict[str, Any]],
    reflections_file: Path,
) -> None:
    with _file_append_lock(reflections_file), open(reflections_file, "a") as rf:
        rf.write(
            json.dumps(
                {
                    "episode": episode,
                    "problem_id": task_item.task_item_id,
                    "contrast_source": episode_log["contrast_source"],
                    "historical_fallback_problem_relation": episode_log[
                        "historical_fallback_problem_relation"
                    ],
                    "contrast_metadata": reflection_pair_meta,
                    "reflection_parent_problem_ids": list(reflection_parent_problem_ids),
                    "reflection": reflection_out,
                    "correct_response": right_attempt,
                    "incorrect_response": wrong_attempt,
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def _prepare_training_reflection_candidates(
    *,
    args,
    task: SingleTurnTask,
    memory: LocalizedEvidenceUCBMemory,
    embedder: Embedder,
    task_item: TaskItem,
    episode: int,
    episode_log: dict[str, Any],
    reflection_out: str,
    reflection_pair_meta: Optional[dict[str, Any]],
    reflection_parent_problem_ids: Sequence[str],
    wrong_attempt: dict[str, Any],
    right_attempt: Optional[dict[str, Any]],
    reflections_file: Path,
    rejected_file: Path,
) -> list[dict[str, Any]]:
    episode_log["reflection_generated"] = True
    episode_log["reflection_output"] = reflection_out
    episode_log["contrast_metadata"] = reflection_pair_meta
    _write_training_reflection_record(
        task_item=task_item,
        episode=episode,
        episode_log=episode_log,
        reflection_out=reflection_out,
        reflection_pair_meta=reflection_pair_meta,
        reflection_parent_problem_ids=reflection_parent_problem_ids,
        wrong_attempt=wrong_attempt,
        right_attempt=right_attempt,
        reflections_file=reflections_file,
    )

    try:
        lessons = parse_reflection(
            reflection_out,
            categorize=True,
            max_lessons=args.num_lessons_per_reflection,
            hygiene=bool(getattr(args, "lesson_junk_filter", True)),
        )
    except Exception as exc:
        print(f"Reflection parsing failed: {exc}")
        episode_log["reflection_error"] = f"parse_failed: {exc}"
        lessons = []

    episode_log["lessons_parsed"] = len(lessons)
    if not lessons:
        return []

    lesson_texts = [lesson for lesson, _label in lessons]
    lesson_labels = [label for _lesson, label in lessons]
    lesson_embs = [embedder.encode_lesson(text) for text in lesson_texts]
    novelty_context = {
        "episode": episode,
        "problem_id": task_item.task_item_id,
        "contrast_source": episode_log["contrast_source"],
        "historical_fallback_problem_relation": episode_log["historical_fallback_problem_relation"],
    }
    with _file_append_lock(rejected_file), open(rejected_file, "a") as reject_writer:
        quality_filtered = _quality_filter_candidate_lessons(
            list(zip(lesson_texts, lesson_labels)),
            lesson_embs,
            args.max_words_per_lesson,
            reject_writer=reject_writer,
            context=novelty_context,
            junk_filter=bool(getattr(args, "lesson_junk_filter", True)),
        )
        episode_log["lessons_after_quality_filter"] = len(quality_filtered)
        filtered = _semantic_filter_novel_candidates(
            quality_filtered,
            memory,
            args.lesson_duplication_threshold,
            reject_writer=reject_writer,
            context=novelty_context,
        )

    filtered = [
        {
            **item,
            "parent_problem_ids": list(reflection_parent_problem_ids),
            "contrast_source": episode_log["contrast_source"],
            "historical_fallback_problem_relation": episode_log[
                "historical_fallback_problem_relation"
            ],
        }
        for item in filtered
    ]
    episode_log["lessons_after_filter"] = len(filtered)
    return filtered


def _count_admission_rollouts(admission_result: Optional[dict[str, Any]]) -> int:
    if not admission_result:
        return 0
    return sum(
        len(result.get("trials", [])) for result in admission_result.get("candidate_results", [])
    )


def _apply_training_admission_result(
    *,
    memory: LocalizedEvidenceUCBMemory,
    prepared_problem: PreparedProblem,
    episode_log: dict[str, Any],
    admission_result: dict[str, Any],
) -> int:
    episode_log["admission_success_rate"] = admission_result["success_rate"]
    episode_log["admission_trials_log"] = admission_result["trials"]
    episode_log["individual_admission_results"] = admission_result["individual_results"]
    episode_log["admission_accepted"] = bool(admission_result["accepted"])
    episode_log["admission_rollout_count"] = _count_admission_rollouts(admission_result)
    if not admission_result["accepted"]:
        print("Admission rejected; discarding lessons.")
        return 0

    added_count = _store_admitted_lessons_from_result(
        memory=memory,
        prepared_problem=prepared_problem,
        admission_result=admission_result,
    )
    episode_log["lessons_added"] = added_count
    return int(added_count > 0)


def _store_admitted_lessons_from_result(
    *,
    memory: LocalizedEvidenceUCBMemory,
    prepared_problem: PreparedProblem,
    admission_result: dict[str, Any],
) -> int:
    added_count = 0
    admitted_results = [
        result for result in admission_result["candidate_results"] if result["admitted"]
    ]
    print(
        "Admission accepted; adding "
        f"{len(admitted_results)} individually admitted lesson(s) to memory."
    )
    for admitted_result in admitted_results:
        item = admitted_result["candidate_lessons"][0]
        added_lesson = memory.add_lesson_with_emb(
            item["lesson"],
            item["label"],
            item["emb"],
            from_correct=True,
            reflection_type="contrastive_admitted",
            parse_origin="raw",
            origin_problem_emb=prepared_problem.semantic_problem_emb,
            parent_problem_ids=item.get("parent_problem_ids"),
            contrast_sources=[item.get("contrast_source")],
            historical_fallback_problem_relations=[
                item.get("historical_fallback_problem_relation")
            ],
            use_embedding_dedupe=True,
        )
        if added_lesson is None:
            continue
        added_count += 1
        # The insight enters the bank credited with the trial that admitted it.
        for admission_trial in admitted_result["trials"]:
            memory.reward_retrieved(
                [added_lesson],
                admission_trial["correct"],
                prepared_problem.problem_id,
                admission_trial["applied_advantage"],
            )
    return added_count


def find_historical_correct_fallback(
    *,
    current_problem_emb,
    current_incorrect_attempt: dict[str, Any],
    past_attempts: Iterable[dict[str, Any]],
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    grouped_correct_attempts: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    group_problem_emb: dict[str, Any] = {}
    for idx, attempt in enumerate(past_attempts):
        if attempt.get("correct") is not True:
            continue
        problem_key = _attempt_problem_key(attempt)
        if problem_key is None:
            continue
        grouped_correct_attempts.setdefault(problem_key, []).append((idx, attempt))
        if problem_key not in group_problem_emb:
            group_problem_emb[problem_key] = attempt.get("embedding")

    if not grouped_correct_attempts:
        return None, None

    current_problem_key = _attempt_problem_key(current_incorrect_attempt)
    current_solution_vec = _to_vec(current_incorrect_attempt.get("solution_embedding"))

    def _choose_attempt_from_group(
        *,
        problem_key: str,
        correct_attempts: list[tuple[int, dict[str, Any]]],
        problem_similarity: float,
        problem_relation: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if current_solution_vec is not None:
            best_attempt = None
            best_solution_sim = -1.0
            best_idx = -1
            for idx, attempt in correct_attempts:
                candidate_solution_vec = _to_vec(attempt.get("solution_embedding"))
                if candidate_solution_vec is None:
                    continue
                solution_sim = cosine(current_solution_vec, candidate_solution_vec)
                if solution_sim > best_solution_sim or (
                    math.isclose(solution_sim, best_solution_sim) and idx > best_idx
                ):
                    best_attempt = attempt
                    best_solution_sim = solution_sim
                    best_idx = idx
            if best_attempt is not None:
                return best_attempt, {
                    "problem_similarity": problem_similarity,
                    "match_mode": "solution_similarity",
                    "problem_key": problem_key,
                    "problem_relation": problem_relation,
                }

        return correct_attempts[-1][1], {
            "problem_similarity": problem_similarity,
            "match_mode": "latest_correct",
            "problem_key": problem_key,
            "problem_relation": problem_relation,
        }

    if current_problem_key is not None and current_problem_key in grouped_correct_attempts:
        return _choose_attempt_from_group(
            problem_key=current_problem_key,
            correct_attempts=grouped_correct_attempts[current_problem_key],
            problem_similarity=1.0,
            problem_relation="same_problem",
        )

    current_problem_vec = _to_vec(current_problem_emb)
    if current_problem_vec is None:
        return None, None

    best_problem_key = None
    best_problem_sim = -1.0
    best_latest_idx = -1
    for problem_key, attempts in grouped_correct_attempts.items():
        problem_vec = _to_vec(group_problem_emb.get(problem_key))
        if problem_vec is None:
            continue
        sim = cosine(current_problem_vec, problem_vec)
        latest_idx = attempts[-1][0]
        if sim > best_problem_sim or (
            math.isclose(sim, best_problem_sim) and latest_idx > best_latest_idx
        ):
            best_problem_key = problem_key
            best_problem_sim = sim
            best_latest_idx = latest_idx

    if best_problem_key is None:
        return None, None

    return _choose_attempt_from_group(
        problem_key=best_problem_key,
        correct_attempts=grouped_correct_attempts[best_problem_key],
        problem_similarity=best_problem_sim,
        problem_relation="different_problem",
    )


def _compute_admission_seed(
    base_seed: int,
    episode: int,
    trial_idx: int,
    lesson_index: Optional[int] = None,
) -> int:
    if lesson_index is None:
        return _compute_generation_seed(base_seed, 5000, episode, trial_idx)
    return _compute_generation_seed(base_seed, 5001, episode, lesson_index, trial_idx)


def _evaluate_admission_candidate(
    *,
    args,
    task: SingleTurnTask,
    llm,
    candidate_lessons: Sequence[dict[str, Any]],
    task_item: TaskItem,
    baseline_accuracy: float,
    baseline_reward: float,
    episode: int,
    lesson_index: Optional[int] = None,
    context_lessons: Optional[Sequence[dict[str, Any]]] = None,
) -> dict[str, Any]:
    context_lessons_to_use = (
        list(context_lessons) if context_lessons is not None else list(candidate_lessons)
    )
    context = _format_lesson_context_from_dicts(context_lessons_to_use)
    prompt = task.build_solve_prompt(task_item.problem, context)
    solve_temp = args.solve_temperature if args.solve_temperature is not None else args.temperature
    solve_top_p = args.solve_top_p if args.solve_top_p is not None else None
    solve_system_prompt = args.solve_system_prompt if _supports_system_prompt(args) else None

    trials = []
    num_correct = 0
    batch_enabled, batch_size = _phase_batching_config(args, "train")
    generation_jobs = []
    for trial_idx in range(args.lesson_admission_trials):
        seed = _compute_admission_seed(
            args.llm_seed,
            episode,
            trial_idx,
            lesson_index=lesson_index,
        )
        admission_job = {
            "args": args,
            "task": task,
            "llm": llm,
            "prompt": prompt,
            "max_new_tokens": args.solve_tokens,
            "temperature": solve_temp,
            "top_p": solve_top_p,
            "system_prompt": solve_system_prompt,
            "eval_mode": False,
            "seed": seed,
        }
        generation_jobs.append(admission_job)
    solve_results = _run_solve_generation_jobs(
        generation_jobs,
        max_workers=batch_size if batch_enabled else 1,
    )
    # Optional concurrent grading of the admission wave (same target per trial).
    pregraded = _pregrade_task_predictions(
        task,
        [
            (task.parse_answer(sr.scored_model_solution), task_item.all_valid_outputs)
            if sr is not None
            else None
            for sr in solve_results
        ],
    )
    for trial_idx, solve_result in enumerate(solve_results):
        if solve_result is None:
            raise RuntimeError("API call failed during lesson admission")
        if pregraded is not None and pregraded[trial_idx] is not None:
            pred = task.parse_answer(solve_result.scored_model_solution)
            verifier_score, is_correct = pregraded[trial_idx]
            evaluation_diagnostics = _get_task_evaluation_diagnostics(task)
        else:
            # parse/score/diagnostics atomic under the grading lock in pipeline mode;
            # identical sequence otherwise.
            pred, verifier_score, is_correct, evaluation_diagnostics = (
                _grade_solve_result_with_diagnostics(
                    task, solve_result, task_item.all_valid_outputs
                )
            )
        reward = _reward_from_metrics(
            args,
            task,
            verifier_score=verifier_score,
            is_correct=is_correct,
        )
        raw_advantage = reward - baseline_reward
        applied_advantage = raw_advantage
        trial_entry = {
            "trial_idx": trial_idx + 1,
            "prompt": prompt,
            "context": context,
            "prediction": pred,
            "verifier_score": verifier_score,
            "correct": is_correct,
            **_task_evaluation_log_fields(evaluation_diagnostics),
            "reward": reward,
            "advantage": raw_advantage,
            "applied_advantage": applied_advantage,
            **solve_result.to_log_dict(),
        }
        num_correct += int(is_correct)
        trials.append(trial_entry)
    num_trials = args.lesson_admission_trials
    success_rate = num_correct / float(num_trials) if num_trials > 0 else 0.0
    admission_margin = float(getattr(args, "lesson_admission_margin", 0.0))
    result = {
        "lesson_index": lesson_index,
        "candidate_lessons": list(candidate_lessons),
        "candidate_lessons_log": _serialize_admission_lessons(candidate_lessons),
        "context_lessons": context_lessons_to_use,
        "context_lessons_log": _serialize_admission_lessons(context_lessons_to_use),
        "context": context,
        "trials": trials,
        "success_rate": success_rate,
        "admission_margin": admission_margin,
        "admitted": (num_trials > 0 and success_rate > (baseline_accuracy + admission_margin)),
    }
    return result


def _should_parallelize_individual_admission(args) -> bool:
    return args.model in REMOTE_PARALLEL_ADMISSION_MODELS


def _evaluate_individual_admission_candidate_safe(
    *,
    args,
    task: SingleTurnTask,
    llm,
    candidate_lesson: dict[str, Any],
    lesson_index: int,
    task_item: TaskItem,
    baseline_accuracy: float,
    baseline_reward: float,
    episode: int,
) -> dict[str, Any]:
    try:
        result = _evaluate_admission_candidate(
            args=args,
            task=task,
            llm=llm,
            candidate_lessons=[candidate_lesson],
            task_item=task_item,
            baseline_accuracy=baseline_accuracy,
            baseline_reward=baseline_reward,
            episode=episode,
            lesson_index=lesson_index,
        )
        result["error"] = None
        return result
    except Exception as exc:
        return {
            "lesson_index": lesson_index,
            "candidate_lessons": [candidate_lesson],
            "context": _format_lesson_context_from_dicts([candidate_lesson]),
            "trials": [],
            "success_rate": None,
            "admitted": False,
            "error": str(exc),
        }


def run_admission_trials(
    *,
    args,
    task: SingleTurnTask,
    llm,
    candidate_lessons: Sequence[dict[str, Any]],
    task_item: TaskItem,
    baseline_accuracy: float,
    baseline_reward: float,
    episode: int,
) -> dict[str, Any]:
    jobs = [
        {"candidate_lesson": lesson, "lesson_index": lesson_index}
        for lesson_index, lesson in enumerate(candidate_lessons)
    ]

    def _run_job(job: dict[str, Any]) -> dict[str, Any]:
        return _evaluate_individual_admission_candidate_safe(
            args=args,
            task=task,
            llm=llm,
            candidate_lesson=job["candidate_lesson"],
            lesson_index=job["lesson_index"],
            task_item=task_item,
            baseline_accuracy=baseline_accuracy,
            baseline_reward=baseline_reward,
            episode=episode,
        )

    if _should_parallelize_individual_admission(args) and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
            results = list(executor.map(_run_job, jobs))
    else:
        results = [_run_job(job) for job in jobs]

    results.sort(key=lambda item: item["lesson_index"])

    accepted_lessons = []
    individual_results = []
    for result in results:
        candidate_lesson = result["candidate_lessons"][0]
        if result["admitted"]:
            accepted_lessons.append(candidate_lesson)
        individual_results.append(
            {
                "lesson_index": result["lesson_index"],
                "lesson": candidate_lesson["lesson"],
                "label": candidate_lesson["label"],
                "admitted": bool(result["admitted"]),
                "success_rate": result["success_rate"],
                "trials": result["trials"],
                "error": result.get("error"),
            }
        )

    return {
        "mode": "individual",
        "accepted": bool(accepted_lessons),
        "accepted_lessons": accepted_lessons,
        "success_rate": None,
        "trials": [],
        "individual_results": individual_results,
        "candidate_results": results,
    }


class _PromptRoutedSGLang:
    """N per-replica SGLangClients; every call routes by
    sha256(prompt) so identical prompts always hit the same replica (radix
    prefix-cache reuse for avg@k eval repeats and admission re-trials).
    Delegates unknown attributes to client 0."""

    def __init__(self, *, model, base_urls, api_key_env):
        from model.sglang_client import SGLangClient

        self._clients = [
            SGLangClient(model=model, base_url=u, api_key_env=api_key_env) for u in base_urls
        ]

    def _pick(self, prompt, messages):
        key = prompt if prompt is not None else json.dumps(messages, sort_keys=True, default=str)
        digest = hashlib.sha256(str(key).encode("utf-8", errors="replace")).digest()
        return self._clients[int.from_bytes(digest[:4], "big") % len(self._clients)]

    def generate_structured(self, prompt=None, *, messages=None, **kwargs):
        return self._pick(prompt, messages).generate_structured(
            prompt=prompt, messages=messages, **kwargs
        )

    def generate(self, prompt, **kwargs):
        return self._pick(prompt, None).generate(prompt, **kwargs)

    def shutdown(self):
        for client in self._clients:
            if hasattr(client, "shutdown"):
                client.shutdown()

    def __getattr__(self, name):
        return getattr(self._clients[0], name)


def _build_sglang_llm(args, url_value: str):
    """Build the client for a comma-separated URL list.

    One URL: a single SGLangClient. Several: prompt-hash routing with
    --sglang-route-by-prompt, round-robin otherwise, with one SDK client per request.
    Used for --sglang-base-url and --sglang-eval-base-url.
    """
    from model.sglang_client import SGLangClient

    base_urls = [u.strip() for u in str(url_value).split(",") if u.strip()]
    client_factory = None
    if len(base_urls) > 1 and getattr(args, "sglang_route_by_prompt", False):
        # Prompt-hash routing: identical prompts (avg@k eval repeats,
        # admission re-trials) always land on the SAME replica, so their
        # prefills hit that replica's radix cache. Scheduling-only.
        llm = _PromptRoutedSGLang(
            model=args.sglang_model,
            base_urls=base_urls,
            api_key_env=args.sglang_api_key_env,
        )
        print(f"[multi-url] PROMPT-HASH routing over {len(base_urls)} replica endpoints")
        return llm
    if len(base_urls) > 1:
        import itertools

        from openai import OpenAI

        url_cycle = itertools.cycle(base_urls)
        cycle_lock = threading.Lock()
        resolved_api_key = os.getenv(args.sglang_api_key_env) or "EMPTY"

        def client_factory():
            with cycle_lock:
                next_url = next(url_cycle)
            return OpenAI(base_url=next_url, api_key=resolved_api_key)

        print(f"[multi-url] round-robin over {len(base_urls)} replica endpoints")
    return SGLangClient(
        model=args.sglang_model,
        base_url=base_urls[0] if base_urls else url_value,
        api_key_env=args.sglang_api_key_env,
        client_factory=client_factory,
    )


# sglang-eval-base-url: when set, eval-phase and baseline-phase generations go to THIS
# client (e.g. a dedicated eval node) while training (solve/reflect/admission) stays on
# the primary. Set once in main(); swapped in at the top of _run_eval_phase_and_log and
# run_baseline_training.
_EVAL_LLM = None


def init_model(args):
    print(f"Initializing {args.model} model...")

    if args.model == "sglang":
        llm = _build_sglang_llm(args, args.sglang_base_url)
    elif args.model == "openai-compatible":
        from model.openai_compatible_client import OpenAICompatibleClient

        api_key = os.getenv(args.openai_compatible_api_key_env)
        if not api_key:
            raise ValueError(
                f"{args.openai_compatible_api_key_env} environment variable is required "
                "for --model openai-compatible"
            )
        llm = OpenAICompatibleClient(
            model=args.openai_compatible_model,
            base_url=args.openai_compatible_base_url,
            api_key=api_key,
        )
    else:
        raise ValueError(f"Unsupported model backend: {args.model}")

    if hasattr(llm, "shutdown"):
        atexit.register(llm.shutdown)
    return llm


def init_task(args):
    return single_turn_tasks.get_task(
        args.task,
        num_train_items=args.num_train_items,
        num_eval_items=args.num_eval_items,
        matchstick_mode=args.matchstick_mode,
        matchstick_eval_file=args.matchstick_eval_file,
        countdown_mode=args.countdown_mode,
        countdown_train_file=args.countdown_train_file,
        countdown_eval_file=args.countdown_eval_file,
        chess960_train_file=args.chess960_train_file,
        chess960_eval_file=args.chess960_eval_file,
        mathconstruct_train_file=args.mathconstruct_train_file,
        mathconstruct_eval_file=args.mathconstruct_eval_file,
        mathconstruct_grade_timeout_s=args.mathconstruct_grade_timeout_s,
        crosspl_train_file=args.crosspl_train_file,
        crosspl_eval_file=args.crosspl_eval_file,
        crosspl_timeout_s=args.crosspl_timeout_s,
        enigmata_task=args.enigmata_task,
        enigmata_train_file=(args.enigmata_train_file or None),
        enigmata_eval_file=(args.enigmata_eval_file or None),
        seed=args.seed,
    )


def _task_uses_verifier_score_for_reward(task: SingleTurnTask) -> bool:
    try:
        return bool(task.uses_verifier_score_for_reward())
    except AttributeError:
        return False


def _use_verifier_score_for_reward(args, task: SingleTurnTask) -> bool:
    return (
        not getattr(args, "use_binary_accuracy", True)
    ) and _task_uses_verifier_score_for_reward(task)


def _reward_from_metrics(
    args,
    task: SingleTurnTask,
    *,
    verifier_score: float,
    is_correct: bool,
) -> float:
    if _use_verifier_score_for_reward(args, task):
        return float(verifier_score)
    return float(bool(is_correct))


def _write_task_baseline_snapshot(
    path: Path,
    memory: LocalizedEvidenceUCBMemory,
    *,
    episode: int,
    rollout: int,
    note: Optional[str] = None,
) -> None:
    record = {
        "episode": episode,
        "rollout": rollout,
        "task_baselines": build_task_baseline_log(memory),
        "task_reward_baselines": build_task_reward_baseline_log(memory),
        "timestamp": time.time(),
    }
    if note is not None:
        record["note"] = note
    _append_jsonl_record(path, record)


def _build_training_state_snapshot(
    *,
    args,
    train_item_index: int,
    shuffled_train_data: Sequence[TaskItem],
    problem_accuracy_stats: Optional[dict[str, dict[str, int]]],
    problem_reward_stats: Optional[dict[str, dict[str, float]]],
) -> dict[str, Any]:
    return {
        "train_item_index": train_item_index,
        "shuffled_train_item_ids": [item.task_item_id for item in shuffled_train_data],
        "enable_biased_problem_sampling": bool(args.enable_biased_problem_sampling),
        "problem_accuracy_stats": (
            {
                task_id: {
                    "episodic_attempts": int(stats["episodic_attempts"]),
                    "episodic_correct": int(stats["episodic_correct"]),
                }
                for task_id, stats in (problem_accuracy_stats or {}).items()
            }
            if problem_accuracy_stats is not None
            else None
        ),
        "problem_reward_stats": (
            {
                task_id: {
                    "episodic_attempts": int(stats["episodic_attempts"]),
                    "episodic_reward_sum": float(stats["episodic_reward_sum"]),
                }
                for task_id, stats in (problem_reward_stats or {}).items()
            }
            if problem_reward_stats is not None
            else None
        ),
        "biased_problem_sampling_stats": (
            {
                task_id: {
                    "episodic_attempts": int(stats["episodic_attempts"]),
                    "episodic_correct": int(stats["episodic_correct"]),
                }
                for task_id, stats in (problem_accuracy_stats or {}).items()
            }
            if args.enable_biased_problem_sampling and problem_accuracy_stats is not None
            else None
        ),
    }


def _run_eval_phase_and_log(
    *,
    args,
    task,
    llm,
    memory: LocalizedEvidenceUCBMemory,
    embedder: Embedder,
    validation_file: Path,
    validation_summary_file: Path,
    episode: int,
    rollout: int,
    accuracy_label: str,
    mean_score_label: str,
    note: Optional[str] = None,
) -> dict[str, Any]:
    # sglang-eval-base-url: all eval generations run on the dedicated eval client when
    # one is configured.
    if _EVAL_LLM is not None:
        llm = _EVAL_LLM
    # stamped start marker so eval walls are decomposable from logs.
    print(f"[eval-start t={time.time():.0f}] {accuracy_label.strip()} (note={note})")
    val_acc, val_std, detailed_results = evaluate_memory_on(
        args,
        task,
        llm,
        memory,
        embedder,
        args.K_eval,
        eval_tokens=args.eval_tokens,
        min_usages=args.min_usages,
    )
    val_mean_score, val_score_std, val_run_scores = _summarize_mean_verifier_scores(
        detailed_results
    )
    print(f"{accuracy_label}: {val_acc:.3f} ± {val_std:.3f}")
    print(f"{mean_score_label}: {val_mean_score:.3f} ± {val_score_std:.3f}")
    _log_validation_results(
        validation_file=validation_file,
        validation_summary_file=validation_summary_file,
        episode=episode,
        rollout=rollout,
        val_acc=val_acc,
        val_std=val_std,
        val_mean_score=val_mean_score,
        val_score_std=val_score_std,
        val_runs=args.val_runs,
        detailed_results=detailed_results,
        val_run_scores=val_run_scores,
        memory_size=len(memory.lessons),
        note=note,
    )
    return {
        "accuracy": val_acc,
        "std": val_std,
        "mean_verifier_score": val_mean_score,
        "verifier_score_std": val_score_std,
        "detailed_results": detailed_results,
        "run_scores": val_run_scores,
    }


def parse_runner_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(
        description="Failure-triggered contrastive memory runner with admission testing"
    )

    parser.add_argument(
        "--task",
        type=str,
        default="matchstick",
        choices=[
            "matchstick",
            "mathgap",
            # Self-mined post-cutoff Chess960 puzzles. Flags:
            # --chess960-train-file/--chess960-eval-file.
            "chess960",
            # Countdown numbers game over reasoning-gym instances. Flags:
            # --countdown-mode/--countdown-train-file/--countdown-eval-file.
            "countdown",
            # Graded by the vendored verifier on the reasoning followed by the final answer;
            # prompt = dataset prompt
            # VERBATIM. Flags:
            # --enigmata-task/--enigmata-train-file/--enigmata-eval-file.
            "enigmata",
            # MathConstruct competition-math constructions. Flags:
            # --mathconstruct-train-file/--mathconstruct-eval-file/
            # --mathconstruct-grade-timeout-s.
            "mathconstruct",
            # CrossPL FFI ctypes/GSL codegen, exec-verified (original grader). Prompt = upstream
            # Instruction VERBATIM; frozen 100/100 split = task defaults. Flags:
            # --crosspl-train-file/--crosspl-eval-file/ --crosspl-timeout-s.
            "crosspl",
        ],
    )
    # ---- Enigmata ----
    parser.add_argument(
        "--enigmata-task",
        type=str,
        default="",
        help="Enigmata subtask (big_bench_symbolic, "
        "hamiltonian_path, hamiltonian_cycle, car_painting, hitori, ...)",
    )
    parser.add_argument(
        "--enigmata-train-file",
        type=str,
        default="",
        help="TRAIN split: basename under data/processed/enigmata/<subtask>/ or an absolute path",
    )
    parser.add_argument(
        "--enigmata-eval-file",
        type=str,
        default="",
        help="EVAL split: basename under data/processed/enigmata/<subtask>/ or an absolute path",
    )
    parser.add_argument(
        "--matchstick-mode",
        type=str,
        default="default",
        choices=["default", "expanded", "expanded-train", "L"],
        help=(
            "Train/eval split for --task matchstick: 'default' = 100 train "
            "/ 100 eval; 'expanded' = same 100 train, 500-problem eval "
            "(matchstick_test_500.jsonl, 100 per type; pair with --num-eval-items 500); "
            "'expanded-train' = 500-problem train pool "
            "(matchstick_train_500.jsonl; pair with --num-train-items 500), 100 eval; "
            "'L' = harder I/V/X/L universe (numerals 1..89), fresh 100 train / 400 eval "
            "(pair with --num-eval-items 400)."
        ),
    )
    parser.add_argument(
        "--matchstick-eval-file",
        type=str,
        default=None,
        help=(
            "Direct override of the matchstick EVAL file (basename under "
            "data/processed/matchstick/evaluation/). Overrides the mode's eval side; "
            "used for sharded parallel evals (e.g. matchstick_test_500.shard0of5.jsonl). "
            "The train pool comes from --matchstick-mode; the train/eval leakage "
            "guard applies to the shard."
        ),
    )
    # ---- Countdown numbers game ----
    parser.add_argument(
        "--countdown-mode",
        type=str,
        default="v1-n6mul",
        choices=["v1-n6mul"],
        help=(
            "Dataset for --task countdown: 'v1-n6mul' = the 100/100 split used in the paper "
            "(n=6 numbers, targets 1000-5000)."
        ),
    )
    parser.add_argument(
        "--chess960-train-file",
        type=str,
        default=None,
        help=(
            "Chess960 TRAIN file: basename under "
            "data/processed/chess960/training/ or an absolute path. "
            "Train/eval leakage guard still applies."
        ),
    )
    parser.add_argument(
        "--mathconstruct-train-file",
        type=str,
        default=None,
        help=(
            "MathConstruct TRAIN file: basename under "
            "data/processed/mathconstruct/training/ or an absolute path "
            ". Default = "
            "frozen mathconstruct_train.jsonl. Leakage guard still applies."
        ),
    )
    parser.add_argument(
        "--mathconstruct-eval-file",
        type=str,
        default=None,
        help=(
            "MathConstruct EVAL file: basename under "
            "data/processed/mathconstruct/evaluation/ or an absolute path. "
            "Default = frozen mathconstruct_eval.jsonl."
        ),
    )
    parser.add_argument(
        "--mathconstruct-grade-timeout-s",
        type=int,
        default=90,
        help=(
            "Per-grade wall timeout (s) inside the "
            "isolated core-mc grader subprocess (mc_grade_one.py; RLIMIT_AS "
            "8 GiB + SIGALRM; the client adds +30 s subprocess margin). 90 = "
            "the default; reference solutions grade in "
            "well under 1 s."
        ),
    )
    parser.add_argument(
        "--crosspl-train-file",
        type=str,
        default=None,
        help=(
            "CrossPL TRAIN file: basename under the CrossPL data folder "
            "(../crosspl_env/data, or CROSSPL_DATA_DIR) or an absolute path"
            ". Default = frozen crosspl_train.jsonl."
        ),
    )
    parser.add_argument(
        "--crosspl-eval-file",
        type=str,
        default=None,
        help=(
            "CrossPL EVAL file: basename under the CrossPL data folder "
            "(../crosspl_env/data, or CROSSPL_DATA_DIR) or an absolute path. Default = frozen "
            "crosspl_eval.jsonl."
        ),
    )
    parser.add_argument(
        "--crosspl-timeout-s",
        type=int,
        default=60,
        help=(
            "Per-grade wall timeout (s) for the CrossPL "
            "exec grader (gold-verified at 60; CPU rlimit = 2x this)."
        ),
    )
    parser.add_argument(
        "--chess960-eval-file",
        type=str,
        default=None,
        help=(
            "Chess960 EVAL file: basename under "
            "data/processed/chess960/evaluation/ or an absolute path."
        ),
    )
    parser.add_argument(
        "--countdown-train-file",
        type=str,
        default=None,
        help=(
            "Direct override of the countdown TRAIN file "
            "(basename under data/processed/countdown/training/). The train/eval "
            "leakage guard still applies."
        ),
    )
    parser.add_argument(
        "--countdown-eval-file",
        type=str,
        default=None,
        help=(
            "Direct override of the countdown EVAL file "
            "(basename under data/processed/countdown/evaluation/)."
        ),
    )
    parser.add_argument("--num-train-items", type=int, default=10)
    parser.add_argument("--num-eval-items", type=int, default=100)

    parser.add_argument("--load-from-past-run", type=str, default=None)
    parser.add_argument(
        "--eval-only",
        type=str2bool,
        default=False,
        help="Load an existing run and rerun eval at the current checkpoint without any new training episodes.",
    )

    parser.add_argument("--max-rollouts", type=int, default=2000)
    parser.add_argument("--K-train", type=int, default=25)
    parser.add_argument("--K-eval", type=int, default=25)
    parser.add_argument("--eval-period", type=int, default=250)
    parser.add_argument("--snapshot-period", type=int, default=50)
    parser.add_argument("--save-period", type=int, default=50)

    parser.add_argument("--lesson-admission-trials", type=int, default=1)
    parser.add_argument(
        "--num-train-batch-calls",
        type=int,
        default=5,
        help="Number of training episodes in flight. Baseline passes use the same number unless --num-baseline-train-batch-calls is given (default: 5)",
    )
    parser.add_argument(
        "--use-batching-in-baseline-train",
        type=str2bool,
        default=None,
        help="Set to False to run the baseline passes one request at a time (default: concurrent requests)",
    )
    parser.add_argument(
        "--num-baseline-train-batch-calls",
        type=int,
        default=None,
        help="Override train batch size for baseline training only. When omitted, baseline train reuses --num-train-batch-calls (default effective value: 5)",
    )
    parser.add_argument(
        "--use-batching-in-eval",
        type=str2bool,
        default=False,
        help="For supported remote models, batch eval solve calls with concurrent API requests (default: false)",
    )
    parser.add_argument(
        "--num-eval-batch-calls",
        type=int,
        default=10,
        help="Maximum number of concurrent API calls per eval batch window when --use-batching-in-eval=true (default: 10)",
    )
    parser.add_argument(
        "--knn-max-z",
        type=int,
        default=10,
        help="Fixed number of nearest past problems used when estimating local lesson utility. If fewer than this are stored, use all available (default: 10)",
    )
    parser.add_argument(
        "--ucb-beta",
        type=float,
        default=0.025,
        help="Training-only UCB exploration strength added to the local advantage score. Larger values bias retrieval toward less-used lessons (default: 0.025)",
    )
    parser.add_argument("--knn-epsilon", type=float, default=1e-8)

    parser.add_argument(
        "--model",
        type=str,
        default="sglang",
        choices=["sglang", "openai-compatible"],
        help="Generation backend preset (default: sglang)",
    )
    parser.add_argument("--sglang-model", type=str, default="openai/gpt-oss-120b")
    parser.add_argument("--sglang-base-url", type=str, default="http://127.0.0.1:30000/v1")
    parser.add_argument(
        "--sglang-eval-base-url",
        type=str,
        default="",
        help=(
            "Optional comma-separated URL list for a "
            "SECOND client stack that serves ALL eval-phase and "
            "baseline-phase generations (split-topology: e.g. a dedicated "
            "eval node), while training solve/reflect/admission generations "
            "stay on --sglang-base-url. Zero eval/training server "
            "contention. Honors --sglang-route-by-prompt over its own URL "
            "set. Empty (default) = one serving stack for everything."
        ),
    )
    parser.add_argument("--sglang-api-key-env", type=str, default="SGLANG_API_KEY")
    parser.add_argument(
        "--embed-process-pool",
        type=int,
        default=0,
        help=(
            "Encode embeddings in N worker PROCESSES "
            "(spawn; each lazily loads a CPU copy of the embedding model) "
            "instead of in-process — sidesteps the GIL/torch-pool "
            "serialization of threaded CPU encodes. "
            "CPU embedder only (ignored for cuda "
            "devices). Sets CORE_EMBED_PROCESS_POOL for the Embedder."
        ),
    )
    parser.add_argument(
        "--disable-streaming",
        type=str2bool,
        default=False,
        help=(
            "Request non-streamed responses everywhere: "
            "ONE response parse per generation instead of ~5k chunk parses. "
            "Attaches a long per-request read timeout "
            "(CORE_NONSTREAM_TIMEOUT_S, default 1800s). Sets "
            "CORE_DISABLE_STREAMING=1 for all clients built by this run."
        ),
    )
    parser.add_argument("--openai-compatible-model", type=str, default=None)
    parser.add_argument("--openai-compatible-base-url", type=str, default=None)
    parser.add_argument(
        "--openai-compatible-api-key-env",
        type=str,
        default="OPENAI_COMPATIBLE_API_KEY",
    )

    parser.add_argument(
        "--embedding-provider",
        type=str,
        default="auto",
        choices=["auto", "sentence-transformers", "openai"],
        help=(
            "Embedding backend. Use openai with --embedding-model text-embedding-3-large "
            "to avoid local embedding inference."
        ),
    )
    parser.add_argument("--embedding-model", type=str, default="jinaai/jina-embeddings-v2-base-en")
    parser.add_argument(
        "--embedding-device",
        type=str,
        default=None,
        help=(
            "Optional device for local sentence-transformers embeddings, such as "
            "cuda:0 or cpu. Defaults to sentence-transformers auto placement; "
            "CORE_EMBEDDING_DEVICE is also honored."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-seed", type=int, default=42)
    parser.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="Optional suffix appended to the output dir name so concurrent "
        "runs (e.g. same-seed replicates) don't share a directory.",
    )

    parser.add_argument("--solve-tokens", type=int, default=32768)
    parser.add_argument("--reflection-tokens", type=int, default=32768)
    parser.add_argument("--eval-tokens", type=int, default=32768)
    # ---- grading-efficiency flags ----
    # Off/serial by default. A task opts into parallel grading by declaring
    # `supports_parallel_grading = True` (its verifier must be stateless).
    parser.add_argument(
        "--grade-concurrency",
        type=int,
        default=1,
        help=(
            "Threads for grading a completed generation wave (1 = serial). Ignored "
            "(stays serial) for tasks that do not declare supports_parallel_grading."
        ),
    )
    parser.add_argument(
        "--generation-refill",
        type=str2bool,
        default=False,
        help=(
            "Continuous refill for the baseline and evaluation phases: keep num_*_batch_calls "
            "requests in flight and top up the moment any one finishes, instead of waiting for "
            "the slowest member of each fixed wave. Refill happens only within a baseline pass or "
            "evaluation run. Records land in completion order (each carries its run and item "
            "index)."
        ),
    )
    parser.add_argument(
        "--pipeline-eval-mode",
        type=str,
        choices=["concurrent", "blocking"],
        default="concurrent",
        help=(
            "How periodic evaluations run. 'concurrent' (default): at each eval-period crossing, "
            "copy the memory and evaluate that frozen snapshot in parallel with training (eval "
            "generations use the --num-eval-batch-calls window on top of the train window; "
            "eval_uses/eval_wins counters are replayed onto the live pool afterward). 'blocking': "
            "stop launching, drain in-flight episodes, evaluate on the live memory, resume."
        ),
    )
    parser.add_argument(
        "--overlap-initial-eval",
        type=str2bool,
        default=False,
        help=(
            "Run the initial evaluation (rollout 0) as a concurrent snapshot evaluation "
            "overlapped with the start of training instead of blocking before the first episode. "
            "The snapshot is taken before any episode is launched, so it sees the same memory as "
            "the blocking initial evaluation. Requires --pipeline-eval-mode concurrent; no effect "
            "when --run-initial-eval is False or on resume."
        ),
    )
    parser.add_argument(
        "--eval-refill-across-runs",
        type=str2bool,
        default=False,
        help=(
            "Run ALL --val-runs eval passes through ONE "
            "continuous refill window instead of refilling within each run "
            "and stopping at a barrier between runs. Per-item seeds are "
            "(run, item)-keyed, so the requests are the same; results are "
            "regrouped per run. Requires --generation-refill True + "
            "--use-batching-in-eval True; no effect when val-runs is 1."
        ),
    )
    parser.add_argument(
        "--sglang-route-by-prompt",
        type=str2bool,
        default=False,
        help=(
            "With a multi-URL --sglang-base-url, route "
            "each request by sha256(prompt) instead of round-robin, so "
            "identical prompts (avg@k eval repeats, admission re-trials) "
            "always hit the same replica and reuse its prefix cache. "
            "Scheduling only."
        ),
    )
    parser.add_argument(
        "--baseline-refill-across-passes",
        type=str2bool,
        default=False,
        help=(
            "Run ALL baseline passes through ONE "
            "continuous refill window. Seeds are (pass, item)-keyed and the "
            "baseline accounting does not depend on the order of the records. "
            "Requires --generation-refill True; no effect with 1 baseline pass."
        ),
    )
    parser.add_argument(
        "--embed-max-tokens",
        type=int,
        default=8192,
        help=(
            "Default 8192 = the jina-embeddings-v2 maximum sequence length. "
            "Truncate text fed to SOLUTION embedding to "
            "~N tokens (N*4 chars). 0 = no truncation. Embedding "
            "cost is quadratic in length. "
            "Changes embedding values (similarity/dedupe semantics)."
        ),
    )
    parser.add_argument(
        "--embed-workers",
        type=int,
        default=0,
        help="background threads for solution embedding (0 = embed inline)",
    )
    parser.add_argument("--api-retries", type=int, default=10)
    parser.add_argument("--train-extended-api-retries", type=int, default=0)
    parser.add_argument("--train-extended-api-backoff-multiplier", type=float, default=1.5)
    parser.add_argument("--train-extended-api-max-delay", type=float, default=60.0)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument(
        "--solve-temperature", type=float, default=None, help="default: --temperature"
    )
    parser.add_argument(
        "--reflection-temperature", type=float, default=None, help="default: --temperature"
    )
    parser.add_argument(
        "--eval-temperature", type=float, default=None, help="default: --temperature"
    )
    parser.add_argument("--solve-top-p", type=float, default=0.95)
    parser.add_argument("--reflection-top-p", type=float, default=0.95)
    parser.add_argument(
        "--reflection-reasoning-effort",
        type=str,
        default="",
        choices=["", "xhigh", "medium", "low"],
        help="pin REFLECTION generations to this "
        "chat-template reasoning_effort (per-call chat_template_kwargs override; "
        "solve/eval keep the client-level effort). '' = off.",
    )
    parser.add_argument("--eval-top-p", type=float, default=0.95)
    parser.add_argument("--solve-system-prompt", type=str, default=None)
    parser.add_argument("--reflection-system-prompt", type=str, default=None)
    parser.add_argument("--eval-system-prompt", type=str, default=None)
    parser.add_argument("--run-initial-eval", type=str2bool, default=True)
    parser.add_argument(
        "--use-binary-accuracy",
        type=str2bool,
        default=True,
        help=(
            "When true, use binary correctness as the reward signal for task reward baselines, "
            "running reward baselines, and advantage calculations, even on tasks that expose "
            "partial-credit verifier scores (default: true)."
        ),
    )
    parser.add_argument("--val-runs", type=int, default=1)
    parser.add_argument(
        "--leave-parent-problems-out-in-train",
        type=str2bool,
        default=False,
        help="Never retrieve or utility-update a lesson on the train problems that appeared in the reflection that generated it.",
    )
    parser.add_argument("--include-past-lessons-in-reflection", type=str2bool, default=True)
    parser.add_argument("--num-lessons-per-reflection", type=int, default=3)
    parser.add_argument("--max-words-per-lesson", type=int, default=50)
    parser.add_argument("--min-usages", type=int, default=25)
    parser.add_argument("--lesson-duplication-threshold", type=float, default=0.95)
    parser.add_argument("--max-lessons", type=int, default=100000)

    parser.add_argument("--run-baseline-train", type=str2bool, default=True)
    parser.add_argument("--num-baseline-train-runs", type=int, default=10)
    parser.add_argument("--load-baseline-train-from", type=str, default=None)
    parser.add_argument(
        "--enable-biased-problem-sampling",
        type=str2bool,
        default=True,
        help=(
            "When true, sample train problems with replacement using weights "
            "w_i = 1 - a_i, where a_i is empirical accuracy from fixed baseline "
            "attempts plus accumulated episodic training attempts."
        ),
    )
    parser.add_argument(
        "--biased-problem-sampling-uniform-mix",
        type=float,
        default=0.5,
        help=(
            "Uniform exploration floor mixed into biased problem sampling probabilities. "
            "0.0 uses pure inverse-accuracy sampling; 0.5 means 50%% of the probability mass "
            "is spread uniformly across all train problems."
        ),
    )
    parser.add_argument(
        "--use-running-problem-accuracy-for-advantage",
        type=str2bool,
        default=True,
        help=(
            "When true, compute train/admission lesson advantage against the current running "
            "problem metric (binary accuracy for standard tasks, running verifier score for "
            "Reasoning Gym-style verifier-scored tasks) using fixed baseline attempts plus "
            "accumulated training attempts so far, instead of the fixed baseline alone."
        ),
    )

    parser.add_argument(
        "--lesson-admission-margin",
        type=float,
        default=0.0,
        help="Admission requires success_rate > baseline_accuracy + this margin (default 0.0).",
    )
    parser.add_argument(
        "--lesson-junk-filter",
        type=str2bool,
        default=True,
        help=(
            "Reject reflection-parse fragments (<3 alphabetic words) as lessons (default: true)."
        ),
    )

    args = parser.parse_args(argv)

    # A per-phase temperature that was not given takes the value of --temperature.
    for phase in ("solve", "reflection", "eval"):
        if getattr(args, f"{phase}_temperature") is None:
            setattr(args, f"{phase}_temperature", args.temperature)

    # Module-level so the grading helpers can read them.
    global _GRADE_CONCURRENCY, _GENERATION_REFILL, _EMBED_MAX_CHARS
    _GRADE_CONCURRENCY = max(1, int(args.grade_concurrency))
    _GENERATION_REFILL = bool(args.generation_refill)
    # ~4 chars/token cap for solution embedding (0 = off).
    _EMBED_MAX_CHARS = max(0, int(args.embed_max_tokens)) * 4

    return args


def validate_runner_args(args) -> None:
    if args.lesson_admission_trials < 1:
        raise ValueError("--lesson-admission-trials must be >= 1")
    if args.num_train_batch_calls < 1:
        raise ValueError("--num-train-batch-calls must be >= 1")
    if args.num_baseline_train_batch_calls is not None and args.num_baseline_train_batch_calls < 1:
        raise ValueError("--num-baseline-train-batch-calls must be >= 1")
    if args.num_eval_batch_calls < 1:
        raise ValueError("--num-eval-batch-calls must be >= 1")
    if args.knn_max_z < 1:
        raise ValueError("--knn-max-z must be >= 1")
    if args.knn_epsilon <= 0:
        raise ValueError("--knn-epsilon must be > 0")
    if args.ucb_beta < 0:
        raise ValueError("--ucb-beta must be >= 0")
    if args.num_lessons_per_reflection < 1:
        raise ValueError("--num-lessons-per-reflection must be >= 1")
    if args.max_words_per_lesson < 1:
        raise ValueError("--max-words-per-lesson must be >= 1")
    if args.api_retries < 1:
        raise ValueError("--api-retries must be >= 1")
    if args.max_rollouts is not None and args.max_rollouts < 1:
        raise ValueError("--max-rollouts must be >= 1")
    if args.train_extended_api_retries < 0:
        raise ValueError("--train-extended-api-retries must be >= 0")
    if args.train_extended_api_backoff_multiplier <= 1.0:
        raise ValueError("--train-extended-api-backoff-multiplier must be > 1.0")
    if args.train_extended_api_max_delay <= 0:
        raise ValueError("--train-extended-api-max-delay must be > 0")
    if args.eval_only and not args.load_from_past_run:
        raise ValueError("--eval-only requires --load-from-past-run")
    if not args.eval_only and args.max_rollouts is None:
        raise ValueError("--max-rollouts is required for a training run")
    if args.model == "sglang":
        if not args.sglang_model:
            raise ValueError("--sglang-model is required for --model sglang")
        if not args.sglang_base_url:
            raise ValueError("--sglang-base-url is required for --model sglang")
    if args.model == "openai-compatible":
        if not args.openai_compatible_model:
            raise ValueError("--openai-compatible-model is required for --model openai-compatible")
        if not args.openai_compatible_base_url:
            raise ValueError(
                "--openai-compatible-base-url is required for --model openai-compatible"
            )
        if not args.openai_compatible_api_key_env:
            raise ValueError(
                "--openai-compatible-api-key-env is required for --model openai-compatible"
            )
    if args.model not in BATCHING_SUPPORTED_MODELS:
        raise ValueError("training requires an OpenAI-compatible serving backend")
    # --sglang-eval-base-url requires --model sglang.
    if getattr(args, "sglang_eval_base_url", ""):
        if args.model != "sglang":
            raise ValueError("--sglang-eval-base-url requires --model sglang")
    # --overlap-initial-eval requires --pipeline-eval-mode concurrent.
    if getattr(args, "overlap_initial_eval", False):
        if getattr(args, "pipeline_eval_mode", "concurrent") != "concurrent":
            raise ValueError(
                "--overlap-initial-eval requires --pipeline-eval-mode concurrent "
                "(blocking mode drains the pipeline for every eval by design)"
            )
    if getattr(args, "eval_refill_across_runs", False):
        if not args.generation_refill:
            raise ValueError("--eval-refill-across-runs requires --generation-refill True")
        if not args.use_batching_in_eval:
            raise ValueError("--eval-refill-across-runs requires --use-batching-in-eval True")
    if getattr(args, "baseline_refill_across_passes", False) and not args.generation_refill:
        raise ValueError("--baseline-refill-across-passes requires --generation-refill True")


# =============================================================================
# TRAINING PIPELINE
#
#   each worker runs ONE episode start-to-finish
#     retrieve (freshest committed memory) -> solve -> grade+credit commit ->
#     [if wrong] reflect -> filter -> admission trials -> lesson commit
#   and the driver keeps up to --num-train-batch-calls episodes in flight,
#   launching a new episode the moment one finishes.
#
# Lessons admitted by episode k become visible to every episode LAUNCHED after k's
# commit. Per-episode generation seeds follow launch order.
#
# Periodic evals, snapshots and saves happen at exact rollout-counter crossings
# (computed atomically with the counter update; validation records carry the true
# crossing rollout).
# =============================================================================


class _PipelineContext:
    """Shared state for pipeline workers. Every field mutation happens under
    _PIPELINE_STATE_LOCK (workers + driver honor this contract)."""

    def __init__(
        self,
        *,
        args,
        task,
        llm,
        memory,
        embedder,
        past_attempts,
        past_attempts_file,
        outputs_file,
        reflections_file,
        rejected_file,
        lessons_file,
        task_baselines_file,
        checkpoint_file,
        shuffled_train_data,
        train_item_index,
        problem_accuracy_stats,
        problem_reward_stats,
        start_episode,
        start_rollout,
        final_rollout,
    ):
        self.args = args
        self.task = task
        self.llm = llm
        self.memory = memory
        self.embedder = embedder
        self.past_attempts = past_attempts
        self.past_attempts_file = past_attempts_file
        self.outputs_file = outputs_file
        self.reflections_file = reflections_file
        self.rejected_file = rejected_file
        self.lessons_file = lessons_file
        self.task_baselines_file = task_baselines_file
        self.checkpoint_file = checkpoint_file
        self.shuffled_train_data = shuffled_train_data
        self.train_item_index = int(train_item_index)
        self.problem_accuracy_stats = problem_accuracy_stats
        self.problem_reward_stats = problem_reward_stats
        self.current_rollout_count = int(start_rollout)
        self.final_rollout = int(final_rollout)
        self.total_episodes = 0
        self.total_rollouts = 0
        self.total_reflections = 0
        self.train_skipped_episodes_due_to_api_failure = 0
        self.last_training_episode = int(start_episode)
        # Crossing work queued by workers, executed by the driver.
        self.eval_queue: list[dict[str, Any]] = []
        self.eval_drain_requests: list[dict[str, Any]] = []


def _snapshot_memory_for_pipeline_eval(memory: LocalizedEvidenceUCBMemory):
    """Deep-copy the memory EXCEPT embed_fn (shared bound method on the live
    embedder — the only non-data attribute). The snapshot is a frozen,
    consistent view for a concurrent eval; caller holds the state lock."""
    memo = {id(memory.embed_fn): memory.embed_fn}
    return _copy_mod.deepcopy(memory, memo)


def _pipeline_eval_counter_state(memory) -> dict[str, tuple[int, int]]:
    return {
        lesson.lesson_id: (int(lesson.eval_uses), int(lesson.eval_wins))
        for lesson in memory.lessons
    }


def _replay_pipeline_eval_counters(
    live_memory: LocalizedEvidenceUCBMemory,
    snapshot_mem,
    before_counts: dict[str, tuple[int, int]],
) -> None:
    """Apply eval_uses/eval_wins deltas accumulated on an eval snapshot back to
    the live pool (diagnostic counters only, not read by retrieval scoring). Caller holds the
    state lock. Lessons retired from the live pool in the interim are skipped."""
    live_by_id = {lesson.lesson_id: lesson for lesson in live_memory.lessons}
    for lesson in snapshot_mem.lessons:
        before_uses, before_wins = before_counts.get(
            lesson.lesson_id, (int(lesson.eval_uses), int(lesson.eval_wins))
        )
        delta_uses = int(lesson.eval_uses) - int(before_uses)
        delta_wins = int(lesson.eval_wins) - int(before_wins)
        if not delta_uses and not delta_wins:
            continue
        live = live_by_id.get(lesson.lesson_id)
        if live is not None:
            live.eval_uses += delta_uses
            live.eval_wins += delta_wins


def _pipeline_launch_episode_state(ctx: "_PipelineContext", episode: int) -> dict[str, Any]:
    """Sample the item, bank baselines, build the episode log, and prepare the
    problem for one pipeline episode. Caller (driver) holds the state lock, so
    sampling/stat reads/problem registration are consistent."""
    args = ctx.args
    memory = ctx.memory
    episode_start_time = time.time()

    problem_sampling_diag = None
    if args.enable_biased_problem_sampling:
        task_item, problem_sampling_diag = _sample_biased_training_item(
            args=args,
            memory=memory,
            train_items=ctx.shuffled_train_data,
            problem_accuracy_stats=ctx.problem_accuracy_stats or {},
            episode=episode,
        )
    else:
        if ctx.train_item_index > 0 and ctx.train_item_index % len(ctx.shuffled_train_data) == 0:
            random.shuffle(ctx.shuffled_train_data)
            print("  [Reshuffled training data for new loop]")
        task_item = ctx.shuffled_train_data[ctx.train_item_index % len(ctx.shuffled_train_data)]
        ctx.train_item_index += 1

    fixed_baseline_accuracy = _baseline_for_task(memory, task_item.task_item_id)
    fixed_baseline_reward = _reward_baseline_for_task(memory, task_item.task_item_id)
    problem_accuracy_snapshot = _problem_accuracy_snapshot_for_task(
        memory,
        task_item.task_item_id,
        ctx.problem_accuracy_stats,
    )
    problem_reward_snapshot = _problem_reward_snapshot_for_task(
        memory,
        task_item.task_item_id,
        ctx.problem_reward_stats,
    )
    if args.use_running_problem_accuracy_for_advantage:
        advantage_baseline_accuracy = problem_accuracy_snapshot["empirical_accuracy"]
        if _use_verifier_score_for_reward(args, ctx.task):
            advantage_baseline_reward = problem_reward_snapshot["empirical_reward"]
            advantage_baseline_type = "running_problem_reward"
            advantage_baseline_metric = "reward"
        else:
            advantage_baseline_reward = advantage_baseline_accuracy
            advantage_baseline_type = "running_problem_accuracy"
            advantage_baseline_metric = "accuracy"
    else:
        advantage_baseline_accuracy = fixed_baseline_accuracy
        if _use_verifier_score_for_reward(args, ctx.task):
            advantage_baseline_reward = fixed_baseline_reward
            advantage_baseline_type = "fixed_problem_reward"
            advantage_baseline_metric = "reward"
        else:
            advantage_baseline_reward = advantage_baseline_accuracy
            advantage_baseline_type = "fixed_problem_baseline"
            advantage_baseline_metric = "accuracy"

    print(
        f"[ep {episode}] launch: problem={task_item.task_item_id} "
        f"b_p={fixed_baseline_accuracy:.3f} a_i={advantage_baseline_reward:.3f} "
        f"({advantage_baseline_type})"
        + (
            f" sampling(w={problem_sampling_diag['sampling_weight']:.3f},"
            f"p={problem_sampling_diag['sampling_probability']:.3f})"
            if problem_sampling_diag is not None
            else ""
        )
    )

    episode_log = _build_training_episode_log(
        args=args,
        task_item=task_item,
        episode=episode,
        rollout_count_before_episode=ctx.current_rollout_count,
        advantage_baseline_accuracy=advantage_baseline_accuracy,
        fixed_baseline_accuracy=fixed_baseline_accuracy,
        advantage_baseline_reward=advantage_baseline_reward,
        fixed_baseline_reward=fixed_baseline_reward,
        advantage_baseline_metric=advantage_baseline_metric,
        advantage_baseline_type=advantage_baseline_type,
        problem_sampling_diag=problem_sampling_diag,
        problem_accuracy_snapshot=problem_accuracy_snapshot,
        problem_reward_snapshot=problem_reward_snapshot,
    )

    prepared_problem = prepare_problem(
        args=args,
        task=ctx.task,
        task_item=task_item,
        llm=ctx.llm,
        embedder=ctx.embedder,
        memory=memory,
        semantic_source=SEMANTIC_SIM_SOURCE,
        split="train",
        register_problem=True,
    )
    episode_log.update(prepared_problem.to_logging_dict())

    return {
        "episode": episode,
        "episode_start_time": episode_start_time,
        "task_item": task_item,
        "prepared_problem": prepared_problem,
        "attempts": episode_log["attempts"],
        "episode_log": episode_log,
        "advantage_baseline_accuracy": advantage_baseline_accuracy,
        "fixed_baseline_accuracy": fixed_baseline_accuracy,
        "advantage_baseline_reward": advantage_baseline_reward,
        "fixed_baseline_reward": fixed_baseline_reward,
        "advantage_baseline_metric": advantage_baseline_metric,
        "advantage_baseline_type": advantage_baseline_type,
    }


def _run_pipeline_episode(ctx: "_PipelineContext", state: dict[str, Any]) -> dict[str, Any]:
    """One full episode lifecycle in a worker thread. Generation calls run
    unlocked (bounded by the train-slot semaphore); every shared-state touch
    is under the state lock."""
    args = ctx.args
    task = ctx.task
    llm = ctx.llm
    memory = ctx.memory
    embedder = ctx.embedder
    episode = state["episode"]
    task_item = state["task_item"]
    prepared_problem = state["prepared_problem"]
    episode_log = state["episode_log"]
    attempts = state["attempts"]
    attempt_idx = TRAIN_ATTEMPTS_PER_PROBLEM
    summary = {
        "episode": episode,
        "episode_rollout_count": 0,
        "reflections_added": 0,
        "skipped_api_failure": False,
        "correct": None,
    }

    with _PIPELINE_STATE_LOCK:
        execution = _prepare_training_attempt_execution(
            args=args,
            task=task,
            llm=llm,
            memory=memory,
            embedder=embedder,
            task_item=task_item,
            prepared_problem=prepared_problem,
            attempt_idx=attempt_idx,
            episode=episode,
            advantage_baseline_accuracy=state["advantage_baseline_accuracy"],
            fixed_baseline_accuracy=state["fixed_baseline_accuracy"],
            advantage_baseline_reward=state["advantage_baseline_reward"],
            fixed_baseline_reward=state["fixed_baseline_reward"],
            advantage_baseline_metric=state["advantage_baseline_metric"],
            advantage_baseline_type=state["advantage_baseline_type"],
        )

    solve_result = _run_generation_job(execution["generation_job"])
    if solve_result is None:
        with _PIPELINE_STATE_LOCK:
            ctx.train_skipped_episodes_due_to_api_failure += 1
            skipped_total = ctx.train_skipped_episodes_due_to_api_failure
        print(
            f"[ep {episode}] Wake attempt failed after retries: API call failed - "
            "no solution generated. Skipping this episode... "
            f"[train_skipped_episodes_due_to_api_failure_total={skipped_total}]"
        )
        summary["skipped_api_failure"] = True
        return summary

    graded = _grade_solve_result_with_diagnostics(task, solve_result, task_item.all_valid_outputs)

    # warm the solution embedding OUTSIDE the state lock.
    if _EMBED_PREFETCH is not None and solve_result.model_solution:
        _EMBED_PREFETCH.prefetch(solve_result.model_solution)

    with _PIPELINE_STATE_LOCK:
        attempt = _finish_training_attempt_execution(
            args=args,
            task=task,
            memory=memory,
            embedder=embedder,
            task_item=task_item,
            prepared_problem=prepared_problem,
            attempt_idx=attempt_idx,
            episode=episode,
            past_attempts=ctx.past_attempts,
            past_attempts_file=ctx.past_attempts_file,
            solve_result=solve_result,
            retrieved=execution["retrieved"],
            retrieval_diag=execution["retrieval_diag"],
            prompt=execution["prompt"],
            context=execution["context"],
            advantage_baseline_accuracy=state["advantage_baseline_accuracy"],
            fixed_baseline_accuracy=state["fixed_baseline_accuracy"],
            advantage_baseline_reward=state["advantage_baseline_reward"],
            fixed_baseline_reward=state["fixed_baseline_reward"],
            advantage_baseline_metric=state["advantage_baseline_metric"],
            advantage_baseline_type=state["advantage_baseline_type"],
            pregraded=graded,
        )
    attempts.append(attempt)
    summary["correct"] = bool(attempt["correct"])

    reflections_added = 0
    if attempt["correct"]:
        print(f"[ep {episode}] Wake attempt succeeded; no reflection for this problem.")
    else:
        # The fallback similarity scan over past attempts runs O(past_attempts) cosine math. The
        # state lock only guards a snapshot copy of the deque; the scan runs unlocked on the
        # snapshot: context selection sees the pool as of snapshot time.
        with _PIPELINE_STATE_LOCK:
            past_attempts_snapshot = list(ctx.past_attempts)
        reflection_context = _select_training_reflection_context(
            prepared_problem=prepared_problem,
            attempts=attempts,
            past_attempts=past_attempts_snapshot,
        )
        _apply_training_reflection_context_to_episode_log(
            episode_log=episode_log,
            reflection_context=reflection_context,
        )
        wrong_attempt = reflection_context["wrong_attempt"]
        right_attempt = reflection_context["right_attempt"]
        if wrong_attempt is None or right_attempt is None:
            print(f"[ep {episode}] No contrastive pair found; skipping reflection.")
        else:
            episode_log["reflection_parent_problem_ids"] = _reflection_parent_problem_ids(
                wrong_attempt, right_attempt
            )
            print(
                f"[ep {episode}] Generating contrastive reflection "
                f"({episode_log['contrast_source']})..."
            )
            reflection_result = _execute_training_reflection_generation(
                args=args,
                task=task,
                llm=llm,
                reflection_context=reflection_context,
                episode=episode,
            )
            reflection_context = reflection_result["reflection_context"]
            _apply_training_reflection_context_to_episode_log(
                episode_log=episode_log,
                reflection_context=reflection_context,
            )
            wrong_attempt = reflection_context["wrong_attempt"]
            right_attempt = reflection_context["right_attempt"]
            reflection_parent_problem_ids = _reflection_parent_problem_ids(
                wrong_attempt, right_attempt
            )
            episode_log["reflection_parent_problem_ids"] = reflection_parent_problem_ids
            if reflection_result["reflection_error"] is not None:
                print(
                    f"[ep {episode}] Reflection generation failed: "
                    f"{reflection_result['reflection_error']}"
                )
                episode_log["reflection_error"] = (
                    f"generation_failed: {reflection_result['reflection_error']}"
                )
            elif reflection_result["reflection_out"] is None:
                print(f"[ep {episode}] No contrastive pair found; skipping reflection.")
            else:
                with _PIPELINE_STATE_LOCK:
                    filtered_lessons = _prepare_training_reflection_candidates(
                        args=args,
                        task=task,
                        memory=memory,
                        embedder=embedder,
                        task_item=task_item,
                        episode=episode,
                        episode_log=episode_log,
                        reflection_out=reflection_result["reflection_out"],
                        reflection_pair_meta=reflection_context["contrast_metadata"],
                        reflection_parent_problem_ids=reflection_parent_problem_ids,
                        wrong_attempt=wrong_attempt,
                        right_attempt=right_attempt,
                        reflections_file=ctx.reflections_file,
                        rejected_file=ctx.rejected_file,
                    )
                if filtered_lessons:
                    episode_log["admission_attempted"] = True
                    admission_bar_accuracy = state["advantage_baseline_accuracy"]
                    admission_result = None
                    admission_error = None
                    try:
                        admission_result = run_admission_trials(
                            args=args,
                            task=task,
                            llm=llm,
                            candidate_lessons=filtered_lessons,
                            task_item=task_item,
                            baseline_accuracy=admission_bar_accuracy,
                            baseline_reward=state["advantage_baseline_reward"],
                            episode=episode,
                        )
                    except Exception as exc:
                        admission_error = str(exc)
                    if admission_error is not None:
                        print(f"[ep {episode}] Lesson admission failed: {admission_error}")
                        episode_log["admission_error"] = admission_error
                    elif admission_result is not None:
                        with _PIPELINE_STATE_LOCK:
                            reflections_added += _apply_training_admission_result(
                                memory=memory,
                                prepared_problem=prepared_problem,
                                episode_log=episode_log,
                                admission_result=admission_result,
                            )

    # Commit: postprocess, rollout accounting, and crossing detection as ONE
    # atomic section so exact-cadence windows partition the counter exactly.
    with _PIPELINE_STATE_LOCK:
        episode_log["rollout_count_before_episode"] = ctx.current_rollout_count
        post_result = _finish_training_episode_postprocess(
            task_item=task_item,
            attempts=attempts,
            episode=episode,
            episode_log=episode_log,
            outputs_file=ctx.outputs_file,
            problem_accuracy_stats=ctx.problem_accuracy_stats,
            problem_reward_stats=ctx.problem_reward_stats,
            episode_start_time=state["episode_start_time"],
            reflections_added=reflections_added,
        )
        previous_rollout_count = ctx.current_rollout_count
        ctx.current_rollout_count += int(post_result["episode_rollout_count"])
        current_rollout_count = ctx.current_rollout_count
        ctx.total_episodes += 1
        ctx.total_rollouts += int(post_result["episode_rollout_count"])
        ctx.total_reflections += int(post_result["reflections_added"])
        ctx.last_training_episode = max(ctx.last_training_episode, episode)
        summary["episode_rollout_count"] = int(post_result["episode_rollout_count"])
        summary["reflections_added"] = int(post_result["reflections_added"])

        args_eval_period = ctx.args.eval_period
        if _progress_period_crossed(
            previous_rollout_count, current_rollout_count, ctx.args.snapshot_period
        ):
            with _file_append_lock(ctx.lessons_file):
                with open(ctx.lessons_file, "a") as lesson_handle:
                    snapshot_memory(memory, lesson_handle, episode, current_rollout_count)
            _write_task_baseline_snapshot(
                ctx.task_baselines_file,
                memory,
                episode=episode,
                rollout=current_rollout_count,
            )
        if _progress_period_crossed(
            previous_rollout_count, current_rollout_count, ctx.args.save_period
        ):
            save_checkpoint(
                memory=memory,
                past_attempts=ctx.past_attempts,
                episode=episode,
                rollout=current_rollout_count,
                checkpoint_path=ctx.checkpoint_file,
                training_state=_build_training_state_snapshot(
                    args=args,
                    train_item_index=ctx.train_item_index,
                    shuffled_train_data=ctx.shuffled_train_data,
                    problem_accuracy_stats=ctx.problem_accuracy_stats,
                    problem_reward_stats=ctx.problem_reward_stats,
                ),
            )
        if (
            _progress_period_crossed(
                previous_rollout_count, current_rollout_count, args_eval_period
            )
            and current_rollout_count < ctx.final_rollout
        ):
            if getattr(args, "pipeline_eval_mode", "concurrent") == "concurrent":
                eval_snapshot = _snapshot_memory_for_pipeline_eval(memory)
                ctx.eval_queue.append(
                    {
                        "episode": episode,
                        "rollout": current_rollout_count,
                        "snapshot": eval_snapshot,
                        "before_counts": _pipeline_eval_counter_state(eval_snapshot),
                    }
                )
                print(
                    f"[ep {episode}] eval crossing at rollout {current_rollout_count} "
                    "-> queued concurrent snapshot eval [exact-cadence]"
                )
            else:
                ctx.eval_drain_requests.append(
                    {"episode": episode, "rollout": current_rollout_count}
                )
                print(
                    f"[ep {episode}] eval crossing at rollout {current_rollout_count} "
                    "-> draining pipeline for blocking eval [exact-cadence]"
                )
    return summary


def _run_pipeline_training_loop(
    *,
    args,
    task,
    llm,
    memory: LocalizedEvidenceUCBMemory,
    embedder: Embedder,
    past_attempts: deque,
    past_attempts_file: Path,
    outputs_file: Path,
    reflections_file: Path,
    rejected_file: Path,
    validation_file: Path,
    validation_summary_file: Path,
    lessons_file: Path,
    task_baselines_file: Path,
    checkpoint_file: Path,
    shuffled_train_data: list,
    train_item_index: int,
    problem_accuracy_stats: Optional[dict[str, dict[str, int]]],
    problem_reward_stats: Optional[dict[str, dict[str, float]]],
    start_episode: int,
    start_rollout: int,
    final_rollout: int,
    overlap_initial_eval: bool = False,
) -> dict[str, Any]:
    global _PIPELINE_GEN_SEMAPHORE
    window = max(1, int(args.num_train_batch_calls))
    ctx = _PipelineContext(
        args=args,
        task=task,
        llm=llm,
        memory=memory,
        embedder=embedder,
        past_attempts=past_attempts,
        past_attempts_file=past_attempts_file,
        outputs_file=outputs_file,
        reflections_file=reflections_file,
        rejected_file=rejected_file,
        lessons_file=lessons_file,
        task_baselines_file=task_baselines_file,
        checkpoint_file=checkpoint_file,
        shuffled_train_data=shuffled_train_data,
        train_item_index=train_item_index,
        problem_accuracy_stats=problem_accuracy_stats,
        problem_reward_stats=problem_reward_stats,
        start_episode=start_episode,
        start_rollout=start_rollout,
        final_rollout=final_rollout,
    )
    _PIPELINE_GEN_SEMAPHORE = threading.BoundedSemaphore(window)
    print(
        "\n[pipeline] continuous episode pipeline: "
        f"window={window} in-flight episodes (train-side generation cap), "
        f"eval mode={getattr(args, 'pipeline_eval_mode', 'concurrent')} "
        f"(eval window={args.num_eval_batch_calls}), "
        f"target rollout {final_rollout} (from {start_rollout})"
    )
    loop_started = time.time()
    eval_futures: list = []

    def _run_concurrent_snapshot_eval(eval_job: dict[str, Any]) -> None:
        # job-dict overrides so the INITIAL eval can ride this path with its own
        # record note/labels (--overlap-initial-eval); periodic evals pass no
        # overrides.
        print(
            f"\n  Evaluation at rollout {eval_job['rollout']} "
            f"(episode {eval_job['episode']}) "
            f"[{eval_job.get('kind', 'exact-cadence')}, concurrent snapshot]"
        )
        _run_eval_phase_and_log(
            args=args,
            task=task,
            llm=llm,
            memory=eval_job["snapshot"],
            embedder=embedder,
            validation_file=validation_file,
            validation_summary_file=validation_summary_file,
            episode=eval_job["episode"],
            rollout=eval_job["rollout"],
            accuracy_label=eval_job.get("accuracy_label", "  Accuracy"),
            mean_score_label=eval_job.get("mean_score_label", "  Mean verifier score"),
            note=eval_job.get("note", "periodic_eval_pipeline_concurrent_snapshot"),
        )
        with _PIPELINE_STATE_LOCK:
            _replay_pipeline_eval_counters(memory, eval_job["snapshot"], eval_job["before_counts"])

    executor = ThreadPoolExecutor(max_workers=window, thread_name_prefix="pipeline-ep")
    eval_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline-eval")
    in_flight: dict = {}
    next_episode = int(start_episode) + 1
    try:
        # overlap-initial-eval: seed the initial eval as a concurrent snapshot job
        # BEFORE any episode launches. No episode has run, so the snapshot content is
        # identical to the blocking initial eval's view (post-consumption pool); the
        # record keeps the initial eval's note/labels and rollout=start_rollout. Rides the
        # same single-worker eval pool + counter replay as periodic evals; a later
        # cadence eval simply queues behind it (evals are serialized by design so server
        # pressure stays train window + ONE eval window).
        if overlap_initial_eval:
            with _PIPELINE_STATE_LOCK:
                initial_snapshot = _snapshot_memory_for_pipeline_eval(memory)
                initial_job = {
                    "episode": int(start_episode),
                    "rollout": int(start_rollout),
                    "snapshot": initial_snapshot,
                    "before_counts": _pipeline_eval_counter_state(initial_snapshot),
                    "note": "initial_evaluation_before_training",
                    "accuracy_label": "Initial accuracy",
                    "mean_score_label": "Initial mean verifier score",
                    "kind": "initial",
                }
            eval_futures.append(eval_pool.submit(_run_concurrent_snapshot_eval, initial_job))
            print(
                "[pipeline] initial eval launched as concurrent snapshot "
                f"(rollout {start_rollout}) — episode launches proceed immediately"
            )
        while True:
            # Surface concurrent-eval failures loudly and promptly.
            for eval_future in list(eval_futures):
                if eval_future.done():
                    eval_future.result()
                    eval_futures.remove(eval_future)

            draining = bool(ctx.eval_drain_requests)
            if not draining:
                while len(in_flight) < window:
                    with _PIPELINE_STATE_LOCK:
                        # budget-aware launch gate: project each in-flight episode at the running
                        # mean rollouts per episode (solve + admissions) instead of 1, and stop
                        # launching when the projected total reaches the target.
                        if ctx.total_episodes > 0:
                            mean_cost = max(1.0, ctx.total_rollouts / ctx.total_episodes)
                        else:
                            mean_cost = 1.0
                        projected = ctx.current_rollout_count + len(in_flight) * mean_cost
                        if projected >= final_rollout:
                            break
                        state = _pipeline_launch_episode_state(ctx, next_episode)
                    in_flight[executor.submit(_run_pipeline_episode, ctx, state)] = next_episode
                    next_episode += 1

            if not in_flight:
                if ctx.eval_drain_requests:
                    drain_jobs = list(ctx.eval_drain_requests)
                    ctx.eval_drain_requests.clear()
                    for drain_job in drain_jobs:
                        print(
                            f"\n  Evaluation at rollout {drain_job['rollout']} "
                            f"(episode {drain_job['episode']}) [exact-cadence, blocking]"
                        )
                        _run_eval_phase_and_log(
                            args=args,
                            task=task,
                            llm=llm,
                            memory=memory,
                            embedder=embedder,
                            validation_file=validation_file,
                            validation_summary_file=validation_summary_file,
                            episode=drain_job["episode"],
                            rollout=drain_job["rollout"],
                            accuracy_label="  Accuracy",
                            mean_score_label="  Mean verifier score",
                            note="periodic_eval_pipeline_blocking",
                        )
                    continue
                with _PIPELINE_STATE_LOCK:
                    finished = ctx.current_rollout_count >= final_rollout
                if finished:
                    break
                # Nothing in flight but target unreached (skipped episodes):
                # loop back to launch more.
                continue

            done, _ = _futures_wait_top(list(in_flight), return_when=FIRST_COMPLETED)
            for fut in done:
                completed_episode = in_flight.pop(fut)
                fut.result()  # propagate worker exceptions (fail loudly)
                with _PIPELINE_STATE_LOCK:
                    current = ctx.current_rollout_count
                    memory_size = len(memory.lessons)
                    queued_evals = list(ctx.eval_queue)
                    ctx.eval_queue.clear()
                for eval_job in queued_evals:
                    eval_futures.append(eval_pool.submit(_run_concurrent_snapshot_eval, eval_job))
                elapsed_hours = max((time.time() - loop_started) / 3600.0, 1e-9)
                session_rate = (current - start_rollout) / elapsed_hours
                # wall-clock stamp on heartbeats so run phases can be decomposed from the log.
                print(
                    f"[pipeline t+{time.time() - loop_started:.0f}s] ep {completed_episode} committed | "
                    f"rollouts {current}/{final_rollout} | in-flight {len(in_flight)} | "
                    f"lessons {memory_size} | {session_rate:.0f} rollouts/h this session"
                )

        for eval_future in eval_futures:
            eval_future.result()
    finally:
        _PIPELINE_GEN_SEMAPHORE = None
        executor.shutdown(wait=True)
        eval_pool.shutdown(wait=True)

    return {
        "total_episodes": ctx.total_episodes,
        "total_rollouts": ctx.total_rollouts,
        "total_reflections": ctx.total_reflections,
        "train_skipped_episodes_due_to_api_failure": ctx.train_skipped_episodes_due_to_api_failure,
        "current_rollout_count": ctx.current_rollout_count,
        "last_training_episode": ctx.last_training_episode,
        "train_item_index": ctx.train_item_index,
    }


def main():
    args = parse_runner_args()

    np.random.seed(args.seed)
    random.seed(args.seed)

    validate_runner_args(args)

    if args.load_from_past_run:
        out_dir = Path(args.load_from_past_run)
        config_path = out_dir / "config.json"
        if not config_path.exists():
            raise ValueError(f"Missing config.json in past run directory: {out_dir}")
        loaded_config = json.loads(config_path.read_text())
        if loaded_config.get("algorithm_version") != ALGORITHM_VERSION:
            raise ValueError(
                f"Incompatible run directory: expected algorithm_version={ALGORITHM_VERSION!r}, "
                f"found {loaded_config.get('algorithm_version')!r}"
            )
        saved_args = loaded_config.get("args", {})
        preserve = {
            "load_from_past_run",
            "max_rollouts",
            "eval_only",
            # Serving/connection args: the saved values point at the server of the
            # saved run, so they come from the command line of this invocation,
            # not from the checkpoint.
            "model",
            "sglang_base_url",
            "sglang_eval_base_url",
            "disable_streaming",
            "embed_process_pool",
            "sglang_model",
            "sglang_api_key_env",
            "openai_compatible_base_url",
            "embedding_provider",
            "embedding_model",
            "embedding_device",
            # Evaluation settings: a repeated evaluation of a saved run takes these from its
            # own command line, not from the checkpoint.
            "eval_tokens",
            "val_runs",
            "num_eval_batch_calls",
            "use_batching_in_eval",
            "K_eval",
            "num_eval_items",
            # Eval-set selector: the command-line value wins (the training pool is the same
            # in every mode, so the loaded lesson state stays valid).
            "matchstick_mode",
            # Eval file override: as above.
            "matchstick_eval_file",
            # Client-parallelization knobs. Execution-efficiency only; they must survive resume so
            # they can be changed for a resumed run.
            "embed_workers",
            "grade_concurrency",
            # eval-scheduling knobs: same rationale as embed_workers.
            "pipeline_eval_mode",
            "eval_refill_across_runs",
            # taken from the command line, so config.json records this invocation's scheduling.
            "overlap_initial_eval",
            "eval_temperature",
            "eval_top_p",
            "min_usages",
            "knn_max_z",  # retrieval-ranking setting, taken from the command line as well
        }
        # An evaluation-only run takes its generation seed from the command line, so that
        # repeated evaluations of one bank draw different samples. A resumed training run keeps
        # the saved seed.
        if args.eval_only:
            preserve.add("llm_seed")
        for key, value in saved_args.items():
            if key in preserve:
                continue
            if hasattr(args, key):
                setattr(args, key, value)
        # the option checks must hold on the RESTORED arg set (preserved CLI flags +
        # checkpoint args), not just the CLI one.
        validate_runner_args(args)
    else:
        out_dir = None

    task = init_task(args)
    task_dataset_summary = task.build_dataset_summary(
        train_items=list(getattr(task, "train_data", []) or []),
        eval_items=list(getattr(task, "eval_data", []) or []),
    )

    model_name = _model_output_dir_name(args)

    run_type = "contrastive"

    if out_dir is None:
        base = Path(f"runs/{task.name}")
        model_dir = base / model_name
        run_dir = model_dir / run_type
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_tag = (getattr(args, "run_tag", "") or "").strip()
        out_dir = run_dir / (f"{ts}_{run_tag}" if run_tag else ts)
        model_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        config = {
            "algorithm_version": ALGORITHM_VERSION,
            "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
            "script": Path(__file__).name,
            "task": task.name,
            "args": vars(args),
            "task_dataset_summary": task_dataset_summary,
        }
        (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    else:
        print(f"Loading from past run: {out_dir}")

    actual_train_items = (
        len(task.train_data) if getattr(task, "train_data", None) is not None else 0
    )
    actual_eval_items = len(task.eval_data) if getattr(task, "eval_data", None) is not None else 0
    print("\n" + "=" * 60)
    print("DATASET SIZE SUMMARY")
    print("=" * 60)
    print(f"Task: {task.name}")
    print(f"Requested train items:     {args.num_train_items}")
    print(f"Actual train items:        {actual_train_items}")
    print(f"Biased problem sampling:   {args.enable_biased_problem_sampling}")
    print(f"Biased sampling mix eps:   {args.biased_problem_sampling_uniform_mix}")
    print(f"Running advantage baseline: {args.use_running_problem_accuracy_for_advantage}")
    print(f"Binary reward/advantage:   {args.use_binary_accuracy}")
    print(f"Requested eval items:      {args.num_eval_items}")
    print(f"Actual eval items:         {actual_eval_items}")
    print("=" * 60)

    if task_dataset_summary:
        print("TASK-SPECIFIC DATASET SUMMARY")
        print("=" * 60)
        for key, value in task_dataset_summary.items():
            if value in (None, "", [], {}):
                continue
            label = key.replace("_", " ")
            if isinstance(value, (dict, list)):
                rendered = json.dumps(value, sort_keys=True)
            else:
                rendered = str(value)
            print(f"{label}: {rendered}")
        print("=" * 60)

    outputs_file = out_dir / "outputs.jsonl"
    reflections_file = out_dir / "reflections.jsonl"
    validation_file = out_dir / "validation.jsonl"
    validation_summary_file = out_dir / "validation_summary.jsonl"
    lessons_file = out_dir / "lessons_snapshots.jsonl"
    rejected_file = out_dir / "rejected_lessons.jsonl"
    task_baselines_file = out_dir / "task_baselines.jsonl"
    past_attempts_file = out_dir / "past_attempts.jsonl"
    baseline_train_file = out_dir / "baseline_train.jsonl"
    checkpoint_file = out_dir / "checkpoint.json"

    # client transport knobs must be in the environment BEFORE any client is constructed
    # (primary + eval llm + routed replicas).
    if getattr(args, "disable_streaming", False):
        os.environ["CORE_DISABLE_STREAMING"] = "1"
    if getattr(args, "embed_process_pool", 0):
        os.environ["CORE_EMBED_PROCESS_POOL"] = str(int(args.embed_process_pool))
    llm = init_model(args)
    if hasattr(llm, "request_settings"):
        # one line per invocation: what the client adds to every request (top-k, reasoning effort)
        record = {
            "timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
            "eval_only": bool(args.eval_only),
            **llm.request_settings(),
        }
        print(f"[client] request settings: {record}")
        with open(out_dir / "client_settings.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
    # --sglang-eval-base-url: build the dedicated eval/baseline client and expose
    # it via the module global consumed by _run_eval_phase_and_log and
    # run_baseline_training.
    if getattr(args, "sglang_eval_base_url", ""):
        global _EVAL_LLM
        _EVAL_LLM = _build_sglang_llm(args, args.sglang_eval_base_url)
        if hasattr(_EVAL_LLM, "shutdown"):
            atexit.register(_EVAL_LLM.shutdown)
        print(
            "[split-eval] eval+baseline generations -> "
            f"{args.sglang_eval_base_url} (training stays on --sglang-base-url)"
        )
    embedder = Embedder(
        name=args.embedding_model,
        provider=args.embedding_provider,
        device=args.embedding_device,
    )
    # print the embedder settings this run actually uses.
    print(
        f"[embedder] model={args.embedding_model} provider={args.embedding_provider} "
        f"embed_max_tokens={int(args.embed_max_tokens)} (chars cap {_EMBED_MAX_CHARS}) "
        f"st_max_seq_length={getattr(getattr(embedder, '_sentence_transformer', None), 'max_seq_length', 'lazy-load')}",
        flush=True,
    )
    if getattr(args, "embed_workers", 0) and int(args.embed_workers) > 0:
        global _EMBED_PREFETCH
        _EMBED_PREFETCH = _EmbedPrefetcher(embedder, int(args.embed_workers))
        print(f"[embed-prefetch] ON: {int(args.embed_workers)} workers")
    memory = LocalizedEvidenceUCBMemory(
        embed_fn=embedder.encode_lesson,
        max_lessons=args.max_lessons,
        dedupe_threshold=args.lesson_duplication_threshold,
        clip_cosine_sim=True,
        knn_max_z=args.knn_max_z,
        ucb_beta=args.ucb_beta,
        knn_epsilon=args.knn_epsilon,
    )
    memory.use_split_local_utility = False
    memory.leave_parent_problems_out_in_train = bool(args.leave_parent_problems_out_in_train)

    start_episode = 0
    start_rollout = 0
    checkpoint_has_rollout = True
    training_state = None
    if args.load_from_past_run:
        start_episode, start_rollout, checkpoint_has_rollout, past_attempts, training_state = (
            load_checkpoint(
                checkpoint_path=checkpoint_file,
                memory=memory,
            )
        )
        if start_episode > 0 and not checkpoint_has_rollout:
            raise ValueError("Cannot resume this checkpoint: it has no rollout counter.")
        if args.use_binary_accuracy:
            _sync_reward_baselines_to_accuracy(memory)
        if args.leave_parent_problems_out_in_train and memory.lessons:
            memory.ensure_lesson_parent_problem_ids()
        if args.eval_only:
            final_rollout = start_rollout
            print(
                "Will run eval only at loaded checkpoint "
                f"(episode {start_episode}, rollout {start_rollout})"
            )
        else:
            final_rollout = int(args.max_rollouts)
            remaining = max(0, final_rollout - start_rollout)
            print(f"Will run until rollout {final_rollout} ({remaining} remaining rollouts)")
    else:
        past_attempts = load_recent_past_attempts(past_attempts_file)
        final_rollout = int(args.max_rollouts)
        print(f"Will run until rollout {final_rollout}")

    baseline_items = list(task.train_data)
    baseline_items_description = "training items"
    baseline_split_lookup = {item.task_item_id: "train" for item in task.train_data}

    if not args.load_from_past_run:
        if args.load_baseline_train_from:
            load_baselines_from_baseline_train_jsonl(
                args.load_baseline_train_from,
                memory,
                expected_problem_ids=[item.task_item_id for item in baseline_items],
                use_binary_accuracy=args.use_binary_accuracy,
            )
            import_baseline_train_attempts_into_past_attempts(
                baseline_train_file_path=args.load_baseline_train_from,
                args=args,
                task=task,
                llm=llm,
                embedder=embedder,
                past_attempts=past_attempts,
                past_attempts_file=past_attempts_file,
                baseline_items=baseline_items,
                baseline_split_lookup=baseline_split_lookup,
            )
            _write_task_baseline_snapshot(
                task_baselines_file,
                memory,
                episode=0,
                rollout=0,
                note="loaded_from_baseline_train_jsonl",
            )
            if args.run_baseline_train:
                print("\nContinuing baseline training with additional runs...")
                run_baseline_training(
                    args,
                    task,
                    llm,
                    memory,
                    baseline_train_file,
                    baseline_items=baseline_items,
                    baseline_items_description=baseline_items_description,
                    baseline_split_lookup=baseline_split_lookup,
                    past_attempts=past_attempts,
                    past_attempts_file=past_attempts_file,
                    embedder=embedder,
                )
                _write_task_baseline_snapshot(
                    task_baselines_file,
                    memory,
                    episode=0,
                    rollout=0,
                    note="baseline_training_complete_after_loading",
                )
        elif args.run_baseline_train:
            run_baseline_training(
                args,
                task,
                llm,
                memory,
                baseline_train_file,
                baseline_items=baseline_items,
                baseline_items_description=baseline_items_description,
                baseline_split_lookup=baseline_split_lookup,
                past_attempts=past_attempts,
                past_attempts_file=past_attempts_file,
                embedder=embedder,
            )
            _write_task_baseline_snapshot(
                task_baselines_file,
                memory,
                episode=0,
                rollout=0,
                note="baseline_training_complete",
            )
        else:
            raise ValueError(
                "This runner requires fixed per-problem baselines. "
                "Provide --run-baseline-train=true or --load-baseline-train-from."
            )

        ensure_fixed_train_baselines(task.train_data, memory)

    # overlap-initial-eval: hand the initial eval to the pipeline loop as a concurrent
    # snapshot job instead of blocking here (~one full eval window of pure serialization
    # per run otherwise; memory is not mutated between this site and pipeline-loop
    # entry, so the eval sees identical content either way).
    overlap_initial_eval_active = bool(
        args.run_initial_eval
        and not args.load_from_past_run
        and not args.eval_only
        and getattr(args, "overlap_initial_eval", False)
        and getattr(args, "pipeline_eval_mode", "concurrent") == "concurrent"
    )
    if args.run_initial_eval and not args.load_from_past_run:
        print("\n" + "=" * 60)
        print("INITIAL EVALUATION")
        print("=" * 60)
        if overlap_initial_eval_active:
            print(
                "Deferred: will run as a concurrent snapshot eval overlapped "
                "with training start [--overlap-initial-eval]"
            )
        else:
            _run_eval_phase_and_log(
                args=args,
                task=task,
                llm=llm,
                memory=memory,
                embedder=embedder,
                validation_file=validation_file,
                validation_summary_file=validation_summary_file,
                episode=0,
                rollout=0,
                accuracy_label="Initial accuracy",
                mean_score_label="Initial mean verifier score",
                note="initial_evaluation_before_training",
            )
    elif args.load_from_past_run:
        print("\n" + "=" * 60)
        if args.eval_only:
            print(f"EVAL-ONLY FROM CHECKPOINT EPISODE {start_episode} (rollout {start_rollout})")
        else:
            print(f"RESUMING FROM EPISODE {start_episode + 1} (current rollout {start_rollout})")
        print("=" * 60)
        print(f"Memory size: {len(memory.lessons)} lessons")
        print(f"Past attempts: {len(past_attempts)}")
    else:
        print("\n" + "=" * 60)
        print("SKIPPING INITIAL EVALUATION")
        print("=" * 60)
        print("Proceeding directly to training...")

    print("\n" + "=" * 60)
    if args.eval_only:
        print("EVAL-ONLY RUN")
    else:
        print("TRAINING")
    print("=" * 60)
    if args.eval_only:
        print("Skipping training loop and rerunning eval on the loaded checkpoint.")

    shuffled_train_data = list(task.train_data)
    if not shuffled_train_data:
        raise ValueError("No training data available for runner state restoration or training.")

    train_item_index = 0
    problem_accuracy_stats: Optional[dict[str, dict[str, int]]] = None
    problem_reward_stats: Optional[dict[str, dict[str, float]]] = None
    need_problem_accuracy_stats = bool(
        args.enable_biased_problem_sampling or args.use_running_problem_accuracy_for_advantage
    )
    need_problem_reward_stats = bool(
        args.use_running_problem_accuracy_for_advantage
        and _use_verifier_score_for_reward(args, task)
    )
    if need_problem_accuracy_stats:
        problem_accuracy_stats, restored_problem_accuracy_attempts = (
            _restore_problem_accuracy_stats(
                training_state,
                shuffled_train_data,
            )
        )
        if training_state:
            train_item_index = max(0, int(training_state.get("train_item_index", 0)))
        if args.enable_biased_problem_sampling:
            print(
                "Training sampler: biased inverse-accuracy (with replacement), "
                f"uniform mix eps={args.biased_problem_sampling_uniform_mix:.3f}"
            )
        if restored_problem_accuracy_attempts > 0:
            restored_label = (
                "biased problem sampling"
                if args.enable_biased_problem_sampling
                else "running problem accuracy"
            )
            print(
                f"Restored {restored_label} stats from checkpoint "
                f"({restored_problem_accuracy_attempts} episodic attempts)"
            )
    if need_problem_reward_stats:
        problem_reward_stats, restored_problem_reward_attempts = _restore_problem_reward_stats(
            training_state,
            shuffled_train_data,
        )
        if restored_problem_reward_attempts > 0:
            print(
                "Restored running problem reward stats from checkpoint "
                f"({restored_problem_reward_attempts} episodic attempts)"
            )
    if not args.enable_biased_problem_sampling:
        restored_training_order = False
        if training_state:
            saved_ids = training_state.get("shuffled_train_item_ids")
            saved_index = training_state.get("train_item_index", 0)
            if isinstance(saved_ids, list) and len(saved_ids) == len(shuffled_train_data):
                by_id = {item.task_item_id: item for item in shuffled_train_data}
                restored = []
                missing = False
                for task_id in saved_ids:
                    item = by_id.get(task_id)
                    if item is None:
                        missing = True
                        break
                    restored.append(item)
                if not missing:
                    shuffled_train_data = restored
                    train_item_index = max(0, int(saved_index))
                    restored_training_order = True
                    print(f"Restored training order from checkpoint (index={train_item_index})")
        if not restored_training_order:
            random.shuffle(shuffled_train_data)
            train_item_index = 0

    current_rollout_count = start_rollout
    total_reflections = 0
    total_episodes = 0
    total_rollouts = 0
    train_skipped_episodes_due_to_api_failure = 0
    last_training_episode = start_episode
    if not args.eval_only:
        pipeline_totals = _run_pipeline_training_loop(
            args=args,
            task=task,
            llm=llm,
            memory=memory,
            embedder=embedder,
            past_attempts=past_attempts,
            past_attempts_file=past_attempts_file,
            outputs_file=outputs_file,
            reflections_file=reflections_file,
            rejected_file=rejected_file,
            validation_file=validation_file,
            validation_summary_file=validation_summary_file,
            lessons_file=lessons_file,
            task_baselines_file=task_baselines_file,
            checkpoint_file=checkpoint_file,
            shuffled_train_data=shuffled_train_data,
            train_item_index=train_item_index,
            problem_accuracy_stats=problem_accuracy_stats,
            problem_reward_stats=problem_reward_stats,
            start_episode=start_episode,
            start_rollout=start_rollout,
            final_rollout=final_rollout,
            overlap_initial_eval=overlap_initial_eval_active,
        )
        total_episodes = pipeline_totals["total_episodes"]
        total_rollouts = pipeline_totals["total_rollouts"]
        total_reflections = pipeline_totals["total_reflections"]
        train_skipped_episodes_due_to_api_failure = pipeline_totals[
            "train_skipped_episodes_due_to_api_failure"
        ]
        current_rollout_count = pipeline_totals["current_rollout_count"]
        last_training_episode = pipeline_totals["last_training_episode"]
        train_item_index = pipeline_totals["train_item_index"]
    final_episode = last_training_episode

    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)
    _run_eval_phase_and_log(
        args=args,
        task=task,
        llm=llm,
        memory=memory,
        embedder=embedder,
        validation_file=validation_file,
        validation_summary_file=validation_summary_file,
        episode=final_episode,
        rollout=current_rollout_count,
        accuracy_label="Final accuracy",
        mean_score_label="Final mean verifier score",
        note=(
            "eval_only_at_loaded_checkpoint"
            if args.eval_only
            else "final_evaluation_after_training"
        ),
    )

    with open(lessons_file, "a") as f:
        snapshot_memory(memory, f, final_episode, current_rollout_count)
    _write_task_baseline_snapshot(
        task_baselines_file,
        memory,
        episode=final_episode,
        rollout=current_rollout_count,
        note=("final_after_eval_only" if args.eval_only else "final_after_training"),
    )
    save_checkpoint(
        memory=memory,
        past_attempts=past_attempts,
        episode=final_episode,
        rollout=current_rollout_count,
        checkpoint_path=checkpoint_file,
        training_state=_build_training_state_snapshot(
            args=args,
            train_item_index=train_item_index,
            shuffled_train_data=shuffled_train_data,
            problem_accuracy_stats=problem_accuracy_stats,
            problem_reward_stats=problem_reward_stats,
        ),
    )

    print("\n" + "=" * 60)
    if args.eval_only:
        print("EVAL-ONLY SUMMARY")
    else:
        print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"Total episodes: {total_episodes}")
    print(f"Training rollouts: {total_rollouts}")
    print(f"Cumulative training rollouts: {current_rollout_count}")
    print(f"Reflections generated: {total_reflections}")
    print(f"Final memory size: {len(memory.lessons)}")
    print(f"Train skipped episodes due to API failure: {train_skipped_episodes_due_to_api_failure}")
    _print_api_retry_stats_summary()
    print(
        f"Reflection rate: {total_reflections / total_episodes:.3f}"
        if total_episodes > 0
        else "N/A (no episodes completed)"
    )
    print(f"\nResults saved to: {out_dir}")


if __name__ == "__main__":
    main()
