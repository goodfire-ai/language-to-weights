"""
lesson.py

Purpose:
    Defines the `Lesson` dataclass: a persistent record for a learned lesson
    (specific / meta) plus usage statistics.

Key concepts:
    - text: the natural‑language lesson.
    - label: category ("specific" or "meta").
    - from_correct: whether the originating episode was solved correctly (sets priors).
    - emb: embedding vector (list[float]) for similarity scoring at retrieval time.
    - uses / wins: counts for computing a smoothed success (utility) estimate.
    - support: how many near‑duplicate lessons were merged into this one.

Usage:
    - Created after reflection.
    - Stored in the active lesson-memory implementation.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Lesson:
    lesson_id: str
    text: str
    label: str
    emb: List[float]  # Lesson text embedding (used for deduplication)
    from_correct: bool
    reflection_type: str = "vanilla"  # "vanilla" | "contrast" | "self_correct"
    parse_origin: str = "raw"  # "raw" | "fix"
    # Embedding of the problem that generated this lesson (used for similarity)
    origin_problem_emb: Optional[List[float]] = None
    uses: int = 0
    wins: int = 0

    # eval diagnostics (NEVER used for selection; updated only during EVAL)
    eval_uses: int = 0
    eval_wins: int = 0

    support: int = 1
    parent_problem_ids: List[str] = field(default_factory=list)
    contrast_sources: List[str] = field(default_factory=list)
    historical_fallback_problem_relations: List[str] = field(default_factory=list)
