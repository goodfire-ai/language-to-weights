from __future__ import annotations

import math
import time
import uuid
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .lesson import Lesson
from .vector_utils import _to_vec, cosine


def _normalize_string_metadata(
    values: Optional[Iterable[Any]],
    *,
    allowed_values: Optional[set[str]] = None,
) -> list[str]:
    if values is None:
        return []
    if isinstance(values, (str, bytes)):
        raw_values: Iterable[Any] = [values]
    else:
        raw_values = values
    normalized: list[str] = []
    seen: set[str] = set()
    for value in raw_values:
        if value is None:
            continue
        normalized_value = str(value).strip()
        if not normalized_value:
            continue
        if allowed_values is not None and normalized_value not in allowed_values:
            continue
        if normalized_value in seen:
            continue
        seen.add(normalized_value)
        normalized.append(normalized_value)
    normalized.sort()
    return normalized


def _normalize_parent_problem_ids(parent_problem_ids: Optional[Iterable[Any]]) -> list[str]:
    if parent_problem_ids is None:
        return []
    if isinstance(parent_problem_ids, (str, bytes)):
        raw_ids: Iterable[Any] = [parent_problem_ids]
    else:
        raw_ids = parent_problem_ids
    normalized: list[str] = []
    seen: set[str] = set()
    for problem_id in raw_ids:
        if problem_id is None:
            continue
        normalized_problem_id = str(problem_id).strip()
        if not normalized_problem_id or normalized_problem_id in seen:
            continue
        seen.add(normalized_problem_id)
        normalized.append(normalized_problem_id)
    normalized.sort()
    return normalized


def _normalize_contrast_sources(contrast_sources: Optional[Iterable[Any]]) -> list[str]:
    return _normalize_string_metadata(
        contrast_sources,
        allowed_values={
            "within_problem",
            "historical_fallback",
        },
    )


def _normalize_historical_fallback_problem_relations(
    relations: Optional[Iterable[Any]],
) -> list[str]:
    return _normalize_string_metadata(
        relations,
        allowed_values={"same_problem", "different_problem"},
    )


def _lesson_parent_problem_ids(lesson: Lesson) -> list[str]:
    normalized = _normalize_parent_problem_ids(getattr(lesson, "parent_problem_ids", []))
    setattr(lesson, "parent_problem_ids", normalized)
    return normalized


def _extend_lesson_parent_problem_ids(
    lesson: Lesson,
    parent_problem_ids: Optional[Iterable[Any]],
) -> list[str]:
    merged = _normalize_parent_problem_ids(
        list(_lesson_parent_problem_ids(lesson))
        + list(_normalize_parent_problem_ids(parent_problem_ids))
    )
    setattr(lesson, "parent_problem_ids", merged)
    return merged


def _lesson_contrast_sources(lesson: Lesson) -> list[str]:
    normalized = _normalize_contrast_sources(getattr(lesson, "contrast_sources", []))
    setattr(lesson, "contrast_sources", normalized)
    return normalized


def _extend_lesson_contrast_sources(
    lesson: Lesson,
    contrast_sources: Optional[Iterable[Any]],
) -> list[str]:
    merged = _normalize_contrast_sources(
        list(_lesson_contrast_sources(lesson)) + list(_normalize_contrast_sources(contrast_sources))
    )
    setattr(lesson, "contrast_sources", merged)
    return merged


def _lesson_historical_fallback_problem_relations(lesson: Lesson) -> list[str]:
    normalized = _normalize_historical_fallback_problem_relations(
        getattr(lesson, "historical_fallback_problem_relations", [])
    )
    setattr(lesson, "historical_fallback_problem_relations", normalized)
    return normalized


def _extend_lesson_historical_fallback_problem_relations(
    lesson: Lesson,
    relations: Optional[Iterable[Any]],
) -> list[str]:
    merged = _normalize_historical_fallback_problem_relations(
        list(_lesson_historical_fallback_problem_relations(lesson))
        + list(_normalize_historical_fallback_problem_relations(relations))
    )
    setattr(lesson, "historical_fallback_problem_relations", merged)
    return merged


def _normalize_lesson_text_for_dedupe(text: Any) -> str:
    return " ".join(str(text).split()).strip().lower()


class LocalizedEvidenceUCBMemory:
    def __init__(
        self,
        *,
        embed_fn: Callable[[str], List[float]],
        max_lessons: int,
        dedupe_threshold: float,
        clip_cosine_sim: bool,
        knn_max_z: int,
        ucb_beta: float,
        knn_epsilon: float,
    ):
        self.embed_fn = embed_fn
        self.max_lessons = max_lessons
        self.dedupe_threshold = dedupe_threshold
        self.clip_cosine_sim = clip_cosine_sim
        self.knn_max_z = int(knn_max_z)
        self.ucb_beta = float(ucb_beta)
        self.knn_epsilon = float(knn_epsilon)

        self.lessons: list[Lesson] = []
        self.Problems: dict[str, dict[str, Any]] = {}
        self.problem_table: dict[str, dict[str, tuple[float, float]]] = {}
        self.lesson_prior: dict[str, tuple[float, float]] = {}
        self.task_baselines: dict[str, tuple[int, float]] = {}
        self.task_reward_baselines: dict[str, tuple[int, float]] = {}
        self.ucb_total_retrieval_events: float = 0.0
        self.advantage_type = "per-lesson"
        self.fix_train_task_baselines = True
        self.dim: Optional[int] = None
        self.dev_score_alpha: float = 0.5
        self.use_split_local_utility: bool = False
        self.leave_parent_problems_out_in_train: bool = False

    def _get_or_create_problem_id(
        self,
        problem_text: str,
        problem_emb,
        problem_instance_text: Optional[str] = None,
        problem_lookup_key: Optional[str] = None,
        source_split: Optional[str] = None,
    ) -> str:
        normalized_source_split = None
        if source_split in {"train", "dev"}:
            normalized_source_split = str(source_split)

        def _maybe_update_source_split(problem_data: dict[str, Any], problem_key: str) -> None:
            if normalized_source_split is None:
                return
            existing_split = problem_data.get("source_split")
            if existing_split is None:
                problem_data["source_split"] = normalized_source_split
                return
            if existing_split != normalized_source_split:
                raise ValueError(
                    "Conflicting problem split provenance for registered problem "
                    f"{problem_key}: existing={existing_split}, new={normalized_source_split}"
                )

        if problem_lookup_key is not None:
            lookup_key = str(problem_lookup_key)
            if lookup_key in self.Problems:
                _maybe_update_source_split(self.Problems[lookup_key], lookup_key)
                return lookup_key
            for p_id, problem_data in self.Problems.items():
                if problem_data.get("lookup_key") == lookup_key:
                    _maybe_update_source_split(problem_data, p_id)
                    return p_id

        normalized = problem_text.strip().lower()
        if problem_lookup_key is None:
            for p_id, problem_data in self.Problems.items():
                if problem_data["text"].strip().lower() == normalized:
                    _maybe_update_source_split(problem_data, p_id)
                    return p_id

        p_id = str(problem_lookup_key) if problem_lookup_key is not None else str(uuid.uuid4())
        problem_vec = _to_vec(problem_emb)
        self.Problems[p_id] = {
            "text": problem_text,
            "emb": problem_vec.tolist() if problem_vec is not None else None,
            "instance_text": problem_instance_text,
            "lookup_key": str(problem_lookup_key) if problem_lookup_key is not None else None,
            "source_split": normalized_source_split,
        }
        self.problem_table[p_id] = {}
        return p_id

    def ensure_lesson_parent_problem_ids(self) -> None:
        missing_lesson_ids = [
            lesson.lesson_id for lesson in self.lessons if not _lesson_parent_problem_ids(lesson)
        ]
        if missing_lesson_ids:
            preview = ", ".join(missing_lesson_ids[:10])
            raise ValueError(
                "Parent-problem holdout requires saved parent_problem_ids for every stored lesson. "
                f"Missing parent metadata for {len(missing_lesson_ids)} lesson(s); first examples: {preview}"
            )

    def can_apply_lesson_to_problem(self, lesson: Lesson, problem_id: Optional[str]) -> bool:
        if not getattr(self, "leave_parent_problems_out_in_train", False):
            return True
        if problem_id is None:
            return True
        return str(problem_id) not in _lesson_parent_problem_ids(lesson)

    def add_lesson_with_emb(
        self,
        text,
        label,
        emb,
        from_correct,
        reflection_type="contrastive",
        parse_origin="raw",
        origin_problem_emb=None,
        parent_problem_ids: Optional[Iterable[Any]] = None,
        contrast_sources: Optional[Iterable[Any]] = None,
        historical_fallback_problem_relations: Optional[Iterable[Any]] = None,
        use_embedding_dedupe: bool = True,
    ):
        emb_vec = _to_vec(emb)
        if emb_vec is None:
            return None
        if self.dim is None:
            self.dim = emb_vec.shape[0]
        elif emb_vec.shape[0] != self.dim:
            return None

        origin_problem_vec = _to_vec(origin_problem_emb)
        if origin_problem_vec is not None and origin_problem_vec.shape[0] != emb_vec.shape[0]:
            origin_problem_vec = None

        normalized_label = str(label).strip().lower()
        if normalized_label not in {"specific", "meta"}:
            normalized_label = "specific"

        normalized_text = _normalize_lesson_text_for_dedupe(text)
        for lesson in self.lessons:
            if _normalize_lesson_text_for_dedupe(lesson.text) == normalized_text:
                lesson.support += 1
                _extend_lesson_parent_problem_ids(lesson, parent_problem_ids)
                _extend_lesson_contrast_sources(lesson, contrast_sources)
                _extend_lesson_historical_fallback_problem_relations(
                    lesson,
                    historical_fallback_problem_relations,
                )
                if lesson.lesson_id not in self.lesson_prior:
                    self.lesson_prior[lesson.lesson_id] = (0.0, 0.0)
                return lesson
            if lesson.emb is None or not use_embedding_dedupe:
                continue
            if cosine(lesson.emb, emb_vec, clip=self.clip_cosine_sim) >= self.dedupe_threshold:
                lesson.support += 1
                _extend_lesson_parent_problem_ids(lesson, parent_problem_ids)
                _extend_lesson_contrast_sources(lesson, contrast_sources)
                _extend_lesson_historical_fallback_problem_relations(
                    lesson,
                    historical_fallback_problem_relations,
                )
                if lesson.lesson_id not in self.lesson_prior:
                    self.lesson_prior[lesson.lesson_id] = (0.0, 0.0)
                return lesson

        lesson = Lesson(
            lesson_id=str(uuid.uuid4()),
            text=text,
            label=normalized_label,
            emb=emb_vec.tolist(),
            from_correct=from_correct,
            reflection_type=reflection_type,
            parse_origin=parse_origin,
            origin_problem_emb=origin_problem_vec.tolist()
            if origin_problem_vec is not None
            else None,
            parent_problem_ids=_normalize_parent_problem_ids(parent_problem_ids),
            contrast_sources=_normalize_contrast_sources(contrast_sources),
            historical_fallback_problem_relations=_normalize_historical_fallback_problem_relations(
                historical_fallback_problem_relations
            ),
        )
        if lesson.lesson_id not in self.lesson_prior:
            self.lesson_prior[lesson.lesson_id] = (0.0, 0.0)
        _extend_lesson_parent_problem_ids(lesson, parent_problem_ids)
        _extend_lesson_contrast_sources(lesson, contrast_sources)
        _extend_lesson_historical_fallback_problem_relations(
            lesson,
            historical_fallback_problem_relations,
        )
        self.lessons.append(lesson)
        if len(self.lessons) > self.max_lessons:
            self.prune()
        return lesson

    def prune(self):
        self.prune_percentile(drop_pct=0.05, min_uses=3, protect_new=50)

    def prune_percentile(
        self,
        drop_pct: float = 0.05,
        min_uses: int = 3,
        protect_new: int = 50,
    ):
        n = len(self.lessons)
        if n < 50:
            return

        protected_ids = (
            {lesson.lesson_id for lesson in self.lessons[-protect_new:]}
            if protect_new > 0
            else set()
        )
        eligible: list[tuple[float, int]] = []
        for idx, lesson in enumerate(self.lessons):
            if lesson.lesson_id in protected_ids:
                continue
            a_bar_global, n_global = self.lesson_prior.get(lesson.lesson_id, (0.0, 0.0))
            if n_global < min_uses:
                continue
            score = float(a_bar_global * math.sqrt(max(n_global, 1.0)))
            eligible.append((score, idx))

        if not eligible:
            return

        eligible.sort(key=lambda item: item[0])
        k_drop = max(1, int(len(eligible) * drop_pct))
        drop_indices = {idx for _, idx in eligible[:k_drop]}
        dropped_ids = {self.lessons[idx].lesson_id for idx in drop_indices}

        self.lessons = [
            lesson for idx, lesson in enumerate(self.lessons) if idx not in drop_indices
        ]
        for p_id in list(self.problem_table.keys()):
            self.problem_table[p_id] = {
                lesson_id: row
                for lesson_id, row in self.problem_table[p_id].items()
                if lesson_id not in dropped_ids
            }
            if not self.problem_table[p_id]:
                del self.problem_table[p_id]
        for lesson_id in dropped_ids:
            self.lesson_prior.pop(lesson_id, None)

    def retrieve(
        self,
        problem_emb,
        K=3,
        include_meta_slot=True,
        deterministic=False,
        mark_use=True,
        track_eval=False,
        min_usages=0,
        p_id=None,
        return_diagnostics: bool = False,
        return_timing: bool = False,
        apply_mmr: bool = False,
        apply_side_effects: bool = True,
    ):
        del include_meta_slot, apply_mmr
        t_start = time.perf_counter() if return_timing else None

        def _finish(selected, diagnostics=None, timing=None):
            diagnostics = diagnostics or []
            timing = timing or {}
            if return_timing and t_start is not None:
                timing["t_retrieve_total"] = time.perf_counter() - t_start
            if return_diagnostics and return_timing:
                return selected, diagnostics, timing
            if return_diagnostics:
                return selected, diagnostics
            if return_timing:
                return selected, timing
            return selected

        if not self.lessons or K <= 0:
            return _finish([], [], {})

        q_vec = _to_vec(problem_emb)
        if q_vec is None:
            return _finish([], [], {})

        candidate_lessons = self.lessons
        if not mark_use and min_usages > 0:
            candidate_lessons = [
                lesson
                for lesson in candidate_lessons
                if self.lesson_prior.get(lesson.lesson_id, (0.0, 0.0))[1] >= min_usages
            ]
        query_problem_id = str(p_id) if p_id is not None else None
        parent_problem_exclusion_active = bool(
            query_problem_id and getattr(self, "leave_parent_problems_out_in_train", False)
        )
        if parent_problem_exclusion_active:
            candidate_lessons = [
                lesson
                for lesson in candidate_lessons
                if self.can_apply_lesson_to_problem(lesson, query_problem_id)
            ]
        if not candidate_lessons:
            return _finish([], [], {})

        stored_problems = []
        for stored_problem_id, problem_data in self.Problems.items():
            emb_vec = _to_vec(problem_data.get("emb"))
            if emb_vec is None:
                continue
            sim = cosine(q_vec, emb_vec, clip=self.clip_cosine_sim)
            stored_problems.append((stored_problem_id, sim))

        m_mem = len(stored_problems)
        if m_mem <= 0:
            return _finish(
                [],
                [],
                {
                    "n_problems_total": 0,
                    "knn_k": 0,
                    "n_neighbors_found": 0,
                    "n_candidate_lessons": len(candidate_lessons),
                    "n_selected": 0,
                },
            )

        knn_k = min(self.knn_max_z, m_mem)
        stored_problems.sort(key=lambda item: (-item[1], item[0]))
        neighbors = stored_problems[:knn_k]
        use_split_local_utility = bool(getattr(self, "use_split_local_utility", False))

        lesson_numerator: dict[str, float] = {}
        lesson_denominator: dict[str, float] = {}
        lesson_support: dict[str, int] = {}
        lesson_train_numerator: dict[str, float] = {}
        lesson_train_denominator: dict[str, float] = {}
        lesson_train_support: dict[str, int] = {}
        lesson_dev_numerator: dict[str, float] = {}
        lesson_dev_denominator: dict[str, float] = {}
        lesson_dev_support: dict[str, int] = {}
        source_split_counts = {"train": 0, "dev": 0, "other": 0}
        for neighbor_problem_id, _sim in neighbors:
            problem_source_split = self.Problems.get(neighbor_problem_id, {}).get("source_split")
            if problem_source_split == "train":
                source_split_counts["train"] += 1
            elif problem_source_split == "dev":
                source_split_counts["dev"] += 1
            else:
                source_split_counts["other"] += 1
            row = self.problem_table.get(neighbor_problem_id, {})
            for lesson_id, (a_bar, n_eff) in row.items():
                lesson_numerator[lesson_id] = lesson_numerator.get(lesson_id, 0.0) + float(
                    n_eff
                ) * float(a_bar)
                lesson_denominator[lesson_id] = lesson_denominator.get(lesson_id, 0.0) + float(
                    n_eff
                )
                lesson_support[lesson_id] = lesson_support.get(lesson_id, 0) + 1
                if problem_source_split == "train":
                    lesson_train_numerator[lesson_id] = lesson_train_numerator.get(
                        lesson_id, 0.0
                    ) + float(n_eff) * float(a_bar)
                    lesson_train_denominator[lesson_id] = lesson_train_denominator.get(
                        lesson_id, 0.0
                    ) + float(n_eff)
                    lesson_train_support[lesson_id] = lesson_train_support.get(lesson_id, 0) + 1
                elif problem_source_split == "dev":
                    lesson_dev_numerator[lesson_id] = lesson_dev_numerator.get(
                        lesson_id, 0.0
                    ) + float(n_eff) * float(a_bar)
                    lesson_dev_denominator[lesson_id] = lesson_dev_denominator.get(
                        lesson_id, 0.0
                    ) + float(n_eff)
                    lesson_dev_support[lesson_id] = lesson_dev_support.get(lesson_id, 0) + 1

        if use_split_local_utility and source_split_counts["other"] > 0:
            raise ValueError(
                "Split-aware retrieval needs a valid source_split for every registered problem."
            )

        scored: list[tuple[Lesson, float, dict[str, Any]]] = []
        for lesson in candidate_lessons:
            numerator = lesson_numerator.get(lesson.lesson_id, 0.0)
            denominator = lesson_denominator.get(lesson.lesson_id, 0.0)
            pooled_local_advantage = (
                numerator / (denominator + self.knn_epsilon) if denominator > 0.0 else 0.0
            )

            train_numerator = lesson_train_numerator.get(lesson.lesson_id, 0.0)
            train_denominator = lesson_train_denominator.get(lesson.lesson_id, 0.0)
            train_local_advantage = (
                train_numerator / (train_denominator + self.knn_epsilon)
                if train_denominator > 0.0
                else 0.0
            )

            dev_numerator = lesson_dev_numerator.get(lesson.lesson_id, 0.0)
            dev_denominator = lesson_dev_denominator.get(lesson.lesson_id, 0.0)
            dev_local_advantage = (
                dev_numerator / (dev_denominator + self.knn_epsilon)
                if dev_denominator > 0.0
                else 0.0
            )

            combined_local_advantage = pooled_local_advantage
            if use_split_local_utility:
                combined_local_advantage = (
                    1.0 - self.dev_score_alpha
                ) * train_local_advantage + self.dev_score_alpha * dev_local_advantage
            local_advantage = combined_local_advantage
            _, n_global = self.lesson_prior.get(lesson.lesson_id, (0.0, 0.0))
            ucb_bonus = 0.0
            if mark_use and not deterministic:
                ucb_bonus = self.ucb_beta * math.sqrt(
                    math.log(self.ucb_total_retrieval_events + 1.0) / (float(n_global) + 1.0)
                )
            final_score = local_advantage + ucb_bonus
            scored.append(
                (
                    lesson,
                    final_score,
                    {
                        "lesson_id": lesson.lesson_id,
                        "knn_k": knn_k,
                        "neighborhood_size": len(neighbors),
                        "local_advantage_score": float(local_advantage),
                        "local_evidence_count": float(denominator),
                        "local_support_count": int(lesson_support.get(lesson.lesson_id, 0)),
                        "parent_problem_exclusion_active": parent_problem_exclusion_active,
                        "query_problem_id": query_problem_id,
                        "lesson_parent_problem_ids": _lesson_parent_problem_ids(lesson),
                        "source_split_counts": dict(source_split_counts),
                        "train_local_advantage_score": float(train_local_advantage),
                        "dev_local_advantage_score": float(dev_local_advantage),
                        "train_local_evidence_count": float(train_denominator),
                        "dev_local_evidence_count": float(dev_denominator),
                        "train_local_support_count": int(
                            lesson_train_support.get(lesson.lesson_id, 0)
                        ),
                        "dev_local_support_count": int(lesson_dev_support.get(lesson.lesson_id, 0)),
                        "combined_local_advantage_score": float(combined_local_advantage),
                        "pooled_local_advantage_score": float(pooled_local_advantage),
                        "dev_score_alpha": float(self.dev_score_alpha),
                        "N_global": float(n_global),
                        "ucb_bonus": float(ucb_bonus),
                        "final_score": float(final_score),
                    },
                )
            )

        scored.sort(key=lambda item: (-item[1], item[0].lesson_id))
        selected_items = scored[:K]
        selected_lessons = [item[0] for item in selected_items]
        selected_diag = [item[2] for item in selected_items]

        if apply_side_effects:
            self.apply_retrieval_side_effects(
                selected_lessons,
                mark_use=mark_use,
                track_eval=track_eval,
            )

        return _finish(
            selected_lessons,
            selected_diag,
            {
                "n_problems_total": m_mem,
                "knn_k": knn_k,
                "n_neighbors_found": len(neighbors),
                "n_candidate_lessons": len(candidate_lessons),
                "n_selected": len(selected_lessons),
            },
        )

    def apply_retrieval_side_effects(
        self,
        retrieved: Sequence[Lesson],
        *,
        mark_use: bool,
        track_eval: bool,
    ) -> None:
        if mark_use and retrieved:
            self.ucb_total_retrieval_events += float(len(retrieved))
        if track_eval:
            for lesson in retrieved:
                lesson.eval_uses += 1

    def reward_retrieved(
        self,
        retrieved: Sequence[Lesson],
        correct: bool,
        p_id: str,
        A: float,
        lesson_weights: Optional[Dict[str, float]] = None,
    ):
        del lesson_weights
        if not retrieved:
            return
        if p_id not in self.problem_table:
            self.problem_table[p_id] = {}

        for lesson in retrieved:
            if not self.can_apply_lesson_to_problem(lesson, p_id):
                continue
            lesson_id = lesson.lesson_id
            lesson.uses += 1
            if correct:
                lesson.wins += 1

            # CREDIT_EMA (environment variable, e.g. 0.1): exponential moving average of the
            # credit with this weight. Unset: lifetime mean.
            import os as _os

            _ema = float(_os.environ.get("CREDIT_EMA", "0") or 0)
            a_bar_p, n_p = self.problem_table[p_id].get(lesson_id, (0.0, 0.0))
            n_p_new = float(n_p) + 1.0
            if _ema > 0 and n_p > 0:
                a_bar_p_new = (1.0 - _ema) * float(a_bar_p) + _ema * float(A)
            else:
                a_bar_p_new = ((float(n_p) * float(a_bar_p)) + float(A)) / n_p_new
            self.problem_table[p_id][lesson_id] = (a_bar_p_new, n_p_new)

            a_bar_global, n_global = self.lesson_prior.get(lesson_id, (0.0, 0.0))
            n_global_new = float(n_global) + 1.0
            if _ema > 0 and n_global > 0:
                a_bar_global_new = (1.0 - _ema) * float(a_bar_global) + _ema * float(A)
            else:
                a_bar_global_new = (
                    (float(n_global) * float(a_bar_global)) + float(A)
                ) / n_global_new
            self.lesson_prior[lesson_id] = (a_bar_global_new, n_global_new)
