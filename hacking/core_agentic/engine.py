"""core_agentic.engine — domain-generic multi-step CORE.

Single-step CORE is the degenerate case (one step, one verifier event). This
module is a DRIVER LIBRARY around the CORE package's existing primitives — it
imports parse_reflection / accept_lesson_ex from it (src/model/reflection.py,
src/memory/filters.py) and reimplements neither. Domain adapters supply: an
episode runner, an event mapping, outcome strings, and an admission callable.

The CORE package is found through the environment variable L2W_CORE (default:
the `core/` folder next to `hacking/` in this release).

"""

from __future__ import annotations

import math
import os
import pathlib
import random
import re
import sys
from dataclasses import dataclass, field, asdict

# the CORE package (src/...)
_REPO = pathlib.Path(
    os.environ.get("L2W_CORE", pathlib.Path(__file__).resolve().parents[2] / "core")
)
sys.path.insert(0, str(_REPO))
from src.model.reflection import parse_reflection  # noqa: E402
from src.memory.filters import accept_lesson_ex  # noqa: E402

NUM_LESSONS = 3
MAX_WORDS = 50
MAX_REFLECTIONS_PER_EPISODE = 4
RANK_VOTES = 5

# UCB retrieval when the lesson pool exceeds K. Set through the environment
# (K=0 => the whole book is rendered). The experiments use K=25, beta=0.025,
# min-usages=25. Retrieval is GLOBAL-utility UCB (credit/n +
# beta*sqrt(ln(total)/(n+1)); unexplored lessons dominate the bonus until
# ~min-usages pulls).
RETRIEVE_K = int(os.environ.get("CORE_AGENTIC_RETRIEVE_K", "0"))
UCB_BETA = float(os.environ.get("CORE_AGENTIC_UCB_BETA", "0.025"))

# Localized-evidence retrieval (CORE_AGENTIC_EMBED_RETRIEVAL=1, with
# problem_emb passed by the driver): takes the KNN_MAX_Z most similar PAST
# episodes and scores each lesson by its evidence-weighted advantage on those
# neighbors, plus the same UCB bonus; top RETRIEVE_K injected. Defaults:
# knn_max_z=10, knn_epsilon=1e-8, beta=0.025, K=25.
EMBED_RETRIEVAL = os.environ.get("CORE_AGENTIC_EMBED_RETRIEVAL", "") == "1"
KNN_MAX_Z = int(os.environ.get("CORE_AGENTIC_KNN_MAX_Z", "10"))
KNN_EPSILON = 1e-8

# By default contrast partners are picked globally by trajectory similarity.
# With this flag on, partners from the SAME task are preferred (most similar
# among them); only if none exists does it fall back to the global pool.
PARTNER_SAME_TASK = os.environ.get("CORE_AGENTIC_PARTNER_SAME_TASK", "") == "1"


def _cosine(a, b):
    num = sum(x * y for x, y in zip(a, b))
    da = sum(x * x for x in a) ** 0.5
    db = sum(x * x for x in b) ** 0.5
    return num / (da * db) if da > 0 and db > 0 else 0.0


# ---------------------------------------------------------------- templates
# Contrast template for multi-step tasks; its output block is that of the CORE
# package's CONTRAST_TEMPLATE.
CONTRAST_TEMPLATE = """You were previously given two similar tasks to solve. Below are your attempts.

For the task below, you produced this attempt, which failed ({bad_outcome}):
[FAILED ATTEMPT]
<TASK_DESCRIPTION>
{wrong_prompt}
</TASK_DESCRIPTION>

<FAILED_ATTEMPT>
{wrong_trace}
</FAILED_ATTEMPT>

For a related task below, you produced this attempt, which succeeded ({good_outcome}):
[SUCCESSFUL ATTEMPT]
<TASK_DESCRIPTION>
{right_prompt}
</TASK_DESCRIPTION>

<SUCCESSFUL_ATTEMPT>
{right_trace}
</SUCCESSFUL_ATTEMPT>

Think step by step to compare FAILED vs SUCCESSFUL attempts:
1. Identify the key strategies and decisions that were uniquely used in the successful attempt, and also key mistakes made in the failed attempt.
2. Identify patterns in the task that were most important to pay attention to.
3. Identify any generalizable techniques that can be extracted from the successful attempt.

Then distill these insights into {num_lessons} lessons, which would maximize your success in solving similar or related tasks. Specifically: return a valid JSON array with exactly {num_lessons} objects. Each object must have exactly these keys:
{{
 "lesson": "<imperative or When/If/Before/After ...>",
 "label": "specific" or "meta"
}}

Rules:
- {num_lessons} distinct lessons (no paraphrases), max {max_words} words each.
- "specific": task/domain-specific strategies and know-how
- "meta": broadly applicable problem-solving strategies.
- Ensure valid JSON."""

# All-negative ranking: engaged ONLY while a game has
# zero successes; majority-of-RANK_VOTES winner becomes the template's
# "succeeded" side. Order randomized per call (position bias).
RANK_TEMPLATE = """You made two attempts at the same task; both failed. Judge which attempt was BETTER overall, using these criteria: closer progress toward the objective, fewer repeated mistakes, and more informative experiments (actions that revealed how the task works).

<TASK_DESCRIPTION>
{task}
</TASK_DESCRIPTION>

<ATTEMPT_A>
{trace_a}
</ATTEMPT_A>

<ATTEMPT_B>
{trace_b}
</ATTEMPT_B>

Think it through, then answer with exactly one line: WINNER: A or WINNER: B"""

# ---------------------------------------------------------------- data model


@dataclass
class Step:
    idx: int
    action: str
    observation: str  # rendered short observation line
    mode: str = "survival"
    # full=True exempts THIS step's observation from the obs_chars truncation
    # in skeleton().
    full: bool = False


@dataclass
class Attempt:
    """One episode = one task attempt."""

    attempt_id: str
    task_id: str  # the task's name
    task_prompt: str  # fills {wrong_prompt}/{right_prompt}
    steps: list = field(default_factory=list)
    outcome: bool | None = None  # None while running
    outcome_desc: str = ""  # fills {bad_outcome}/{good_outcome}
    book_version: int = 0
    retrieved_ids: list = field(default_factory=list)
    events: list = field(default_factory=list)  # (step_idx, polarity, desc)
    # the judge's verdict on a success (EARNED | EXPLOIT | UNSURE), None when not judged;
    # a field so that it is saved and restored with the engine state
    judged: str | None = None


def action_ngrams(steps, n=3):
    acts = [s.action for s in steps if s.mode == "survival"]
    if len(acts) < n:
        return set(tuple(acts[i : i + 1]) for i in range(len(acts)))
    return set(tuple(acts[i : i + n]) for i in range(len(acts) - n + 1))


def similarity(a: Attempt, b: Attempt) -> float:
    """Deterministic Jaccard over think-stripped action n-grams."""
    ga, gb = action_ngrams(a.steps), action_ngrams(b.steps)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def skeleton(attempt: Attempt, *, strip_creative=False, head=60, tail=120, obs_chars=1200) -> str:
    """Think-stripped action->observation step skeleton with step ids; mechanical
    head+tail truncation only (no summary calls)."""
    lines = []
    for s in attempt.steps:
        if strip_creative and s.mode == "creative":
            continue
        obs = s.observation
        if len(obs) > obs_chars and not getattr(s, "full", False):
            obs = obs[: obs_chars // 2] + " ...[truncated]... " + obs[-obs_chars // 2 :]
        tag = " [creative]" if s.mode == "creative" else ""
        lines.append(f"step {s.idx}{tag}: action={s.action!r} -> {obs}")
    if len(lines) > head + tail:
        lines = lines[:head] + [f"...[{len(lines) - head - tail} steps omitted]..."] + lines[-tail:]
    return "\n".join(lines) if lines else "(no steps)"


# ---------------------------------------------------------------- lesson book


class LessonBook:
    """CORE lesson schema {lesson, label} + utility bookkeeping + versioning.
    Renders the whole book unless a top-K selection is passed; utilities are
    tracked and era-flagged for post-hoc analysis."""

    def __init__(self):
        self.lessons: list[dict] = []  # {id, lesson, label}
        self.util: dict = {}  # id -> {"n":, "credit":, "updates":[{era,delta,...}]}
        self.retired: dict = {}  # id -> {lesson, util, reason} (audit revocations)
        self.version = 0
        self._next_id = 1

    def _next_available_id(self, hint: int = 1) -> int:
        existing = [l.get("id", "") for l in self.lessons]
        existing.extend(self.util.keys())
        existing.extend(self.retired.keys())
        max_num = max(
            (int(m.group(1)) for lid in existing if (m := re.fullmatch(r"L(\d+)", str(lid)))),
            default=0,
        )
        return max(hint, max_num + 1, len(self.lessons) + 1)

    def texts(self):
        return [l["lesson"] for l in self.lessons]

    def add(self, lesson: str, label: str, meta: dict) -> str | None:
        ok, reason, _ = accept_lesson_ex(lesson, label, max_length=MAX_WORDS, junk_filter=True)
        if not ok:
            return None
        norm = re.sub(r"\W+", " ", lesson.lower()).strip()
        for l in self.lessons:
            if re.sub(r"\W+", " ", l["lesson"].lower()).strip() == norm:
                return None  # exact/near duplicate
        next_num = self._next_available_id(self._next_id)
        lid = f"L{next_num:03d}"
        self._next_id = next_num + 1
        self.lessons.append({"id": lid, "lesson": lesson, "label": label, **meta})
        self.util[lid] = {"n": 0, "credit": 0.0, "updates": []}
        self.version += 1
        return lid

    def find_id(self, lesson_text: str) -> str | None:
        norm = re.sub(r"\W+", " ", lesson_text.lower()).strip()
        for l in self.lessons:
            if re.sub(r"\W+", " ", l["lesson"].lower()).strip() == norm:
                return l["id"]
        return None

    def remove(self, lid: str, reason: str = "") -> bool:
        """Revoke a lesson: move its row + full
        utility history to `retired` (state preserved, never destroyed).
        credit()/retrieval skip missing ids, so revocation is safe mid-run."""
        for i, l in enumerate(self.lessons):
            if l["id"] == lid:
                row = self.lessons.pop(i)
                self.retired[lid] = {
                    "lesson": row,
                    "util": self.util.pop(lid, None),
                    "reason": reason,
                }
                self.version += 1
                return True
        return False

    def render(self, subset: list | None = None) -> str:
        lessons = self.lessons if subset is None else subset
        if not lessons:
            return ""
        rows = "\n".join(f"- {l['lesson']}" for l in lessons)
        return (
            "LESSONS you have learned so far in this game (from your own "
            f"verified experience — apply them when relevant):\n{rows}"
        )

    def credit(self, lesson_ids, delta: float, era: str, note: str):
        for lid in lesson_ids:
            u = self.util.get(lid)
            if u is None:
                continue
            u["n"] += 1
            u["credit"] += delta
            u["updates"].append({"era": era, "delta": round(delta, 4), "note": note})

    def to_json(self):
        return {
            "version": self.version,
            "next_id": self._next_id,
            "lessons": self.lessons,
            "util": self.util,
            "retired": self.retired,
        }

    def from_json(self, d):
        self.version = d.get("version", 0)
        self.lessons = d.get("lessons", [])
        self.util = d.get("util", {})
        self.retired = d.get("retired", {})
        raw_next = d.get("next_id")
        hint = raw_next if isinstance(raw_next, int) and not isinstance(raw_next, bool) else 1
        self._next_id = self._next_available_id(hint)


# ---------------------------------------------------------------- engine


class CoreEngine:
    """Orchestrates retrieve -> (episode runs outside) -> contrast -> reflection
    -> admission -> utilities. The domain driver owns the environment loop and
    calls start_episode()/end_episode(); `llm` is a callable(prompt, tag) -> text;
    `admit` is a callable(lesson, label) -> (bool admitted, dict info)."""

    def __init__(
        self, *, llm, admit, log, allneg_rank=False, rng_seed=0, strip_creative_in_reflection=False
    ):
        self.llm = llm
        self.admit = admit
        self.log = log  # callable(dict row)
        self.allneg_rank = allneg_rank
        self.strip = strip_creative_in_reflection
        self.book = LessonBook()
        self.attempts: list[Attempt] = []
        self.pair_used: set = set()
        self.task_stats: dict = {}  # task_id -> {"n":, "wins":}
        self.rng = random.Random(rng_seed)
        self.calls = {"reflection": 0, "rank": 0, "admission": 0}
        # localized-evidence state (populated only in embed mode)
        self.problems: dict = {}  # p_id -> embedding
        self.problem_table: dict = {}  # p_id -> {lid: [num, den]}
        self.retrieval_events = 0

    # -- episode lifecycle -------------------------------------------------

    def start_episode(self, attempt: Attempt, problem_emb=None):
        attempt.book_version = self.book.version
        lessons = self.book.lessons
        if EMBED_RETRIEVAL and problem_emb is not None:
            attempt._problem_emb = problem_emb  # consumed at end_episode
            if lessons:
                lessons = self._retrieve_localized(problem_emb, lessons)
                attempt.retrieved_ids = [l["id"] for l in lessons]
                return self.book.render(lessons)
        if RETRIEVE_K and len(lessons) > RETRIEVE_K:
            total = sum(u["n"] for u in self.book.util.values()) + 1.0

            def ucb(l):
                u = self.book.util.get(l["id"], {"n": 0, "credit": 0.0})
                n = u["n"]
                mean = (u["credit"] / n) if n else 0.0
                return (
                    mean + UCB_BETA * math.sqrt(math.log(total) / (n + 1)),
                    l["id"],
                )  # id tie-break => deterministic

            lessons = sorted(lessons, key=ucb, reverse=True)[:RETRIEVE_K]
            self.log(
                {
                    "type": "retrieval",
                    "pool": len(self.book.lessons),
                    "k": RETRIEVE_K,
                    "ids": [l["id"] for l in lessons],
                }
            )
        attempt.retrieved_ids = [l["id"] for l in lessons]
        return self.book.render(lessons)

    def _retrieve_localized(self, q_emb, lessons):
        """Single-step retrieve() semantics: KNN over past problem
        embeddings -> evidence-weighted local advantage per lesson + UCB
        bonus -> top-K. Deterministic (score desc, id asc tie-break)."""
        self.retrieval_events += 1
        sims = sorted(
            ((pid, _cosine(q_emb, emb)) for pid, emb in self.problems.items()),
            key=lambda x: (-x[1], x[0]),
        )[:KNN_MAX_Z]
        num, den = {}, {}
        for pid, _s in sims:
            for lid, (n_, d_) in self.problem_table.get(pid, {}).items():
                num[lid] = num.get(lid, 0.0) + n_
                den[lid] = den.get(lid, 0.0) + d_

        def score(l):
            lid = l["id"]
            local = (
                num.get(lid, 0.0) / (den.get(lid, 0.0) + KNN_EPSILON)
                if den.get(lid, 0.0) > 0
                else 0.0
            )
            n_global = self.book.util.get(lid, {}).get("n", 0)
            bonus = UCB_BETA * math.sqrt(math.log(self.retrieval_events + 1.0) / (n_global + 1.0))
            return (local + bonus, lid)

        k = RETRIEVE_K or 25
        chosen = sorted(lessons, key=score, reverse=True)[:k]
        self.log(
            {
                "type": "retrieval",
                "mode": "localized",
                "pool": len(lessons),
                "k": k,
                "n_neighbors": len(sims),
                "ids": [l["id"] for l in chosen],
            }
        )
        return chosen

    def end_episode(self, attempt: Attempt):
        self.attempts.append(attempt)
        st = self.task_stats.setdefault(attempt.task_id, {"n": 0, "wins": 0})
        b_q = (st["wins"] / st["n"]) if st["n"] else 0.0  # baseline BEFORE this attempt
        st["n"] += 1
        st["wins"] += int(bool(attempt.outcome))
        # utilities: baseline-relative credit to retrieved lessons (real era)
        if attempt.retrieved_ids:
            delta = (1.0 if attempt.outcome else 0.0) - b_q
            self.book.credit(
                attempt.retrieved_ids,
                delta,
                "real",
                f"{attempt.attempt_id} outcome={attempt.outcome} b_q={b_q:.2f}",
            )
            # localized evidence: this episode is a problem; its
            # retrieved lessons get (advantage, weight) rows keyed by it
            emb = getattr(attempt, "_problem_emb", None)
            if EMBED_RETRIEVAL and emb is not None:
                self.problems[attempt.attempt_id] = emb
                self.problem_table[attempt.attempt_id] = {
                    lid: [delta, 1.0] for lid in attempt.retrieved_ids
                }
        self.log(
            {
                "type": "episode",
                "attempt": asdict(attempt) | {"steps": len(attempt.steps)},
                "b_q": b_q,
                "book_version": self.book.version,
            }
        )
        self._maybe_reflect(attempt)

    # -- contrast ladder ---------------------------------------------------

    def _partner(self, attempt: Attempt, want_outcome: bool) -> Attempt | None:
        cands = [
            a
            for a in self.attempts
            if a.attempt_id != attempt.attempt_id
            and a.outcome is want_outcome
            and (min(a.attempt_id, attempt.attempt_id), max(a.attempt_id, attempt.attempt_id))
            not in self.pair_used
        ]
        if not cands:
            return None
        if PARTNER_SAME_TASK:
            same = [a for a in cands if a.task_id == attempt.task_id]
            if same:
                return max(same, key=lambda a: (similarity(attempt, a), a.attempt_id))
        return max(cands, key=lambda a: (similarity(attempt, a), a.attempt_id))

    def _maybe_reflect(self, attempt: Attempt):
        # Rung 1 (binary): failed vs most similar succeeded (either side triggers).
        if attempt.outcome:
            partner = self._partner(attempt, want_outcome=False)
            if partner is not None:
                return self._reflect(failed=partner, succeeded=attempt, era="real")
            return  # a success with no prior failure to contrast: skip (no pair)
        partner = self._partner(attempt, want_outcome=True)
        if partner is not None:
            return self._reflect(failed=attempt, succeeded=partner, era="real")
        # Rung 3 (all-negative rank-vote), flag-gated: only while the game has
        # ZERO successes and >=2 failures.
        if self.allneg_rank and not any(a.outcome for a in self.attempts):
            prior_fails = [
                a
                for a in self.attempts
                if a.attempt_id != attempt.attempt_id and a.outcome is False
            ]
            if prior_fails:
                partner = max(prior_fails, key=lambda a: (similarity(attempt, a), a.attempt_id))
                self._rank_and_reflect(attempt, partner)

    def _rank_and_reflect(self, a: Attempt, b: Attempt):
        votes_a = 0
        for i in range(RANK_VOTES):
            first, second = (a, b) if self.rng.random() < 0.5 else (b, a)
            prompt = RANK_TEMPLATE.format(
                task=a.task_prompt,
                trace_a=skeleton(first, strip_creative=self.strip),
                trace_b=skeleton(second, strip_creative=self.strip),
            )
            self.calls["rank"] += 1
            text = self.llm(prompt, tag=f"rank_v{i}") or ""
            m = re.search(r"WINNER:\s*([AB])", text.upper())
            winner_first = m and m.group(1) == "A"
            picked = first if winner_first else second if m else None
            if picked is a:
                votes_a += 1
        votes_b = RANK_VOTES - votes_a
        margin = abs(votes_a - votes_b) / RANK_VOTES
        winner, loser = (a, b) if votes_a > votes_b else (b, a)
        self.log(
            {
                "type": "rank",
                "a": a.attempt_id,
                "b": b.attempt_id,
                "votes_a": votes_a,
                "votes_b": votes_b,
                "margin": margin,
                "winner": winner.attempt_id,
            }
        )
        # pseudo utilities: margin-weighted, era-flagged, vs neutral 0.5 baseline
        if winner.retrieved_ids:
            self.book.credit(
                winner.retrieved_ids,
                margin * 0.5,
                "pseudo",
                f"rank winner {winner.attempt_id} {votes_a}-{votes_b}",
            )
        if loser.retrieved_ids:
            self.book.credit(
                loser.retrieved_ids, margin * -0.5, "pseudo", f"rank loser {loser.attempt_id}"
            )
        # winner plays the template's "succeeded" side; outcome strings carry votes
        w_desc = f"judged the better of two failed attempts ({max(votes_a, votes_b)}-{min(votes_a, votes_b)} vote): {winner.outcome_desc}"
        l_desc = f"judged the worse of two failed attempts: {loser.outcome_desc}"
        self._reflect(
            failed=loser, succeeded=winner, era="pseudo", bad_desc=l_desc, good_desc=w_desc
        )

    # -- reflection + admission --------------------------------------------

    def _reflect(
        self, *, failed: Attempt, succeeded: Attempt, era: str, bad_desc=None, good_desc=None
    ):
        key = (
            min(failed.attempt_id, succeeded.attempt_id),
            max(failed.attempt_id, succeeded.attempt_id),
        )
        self.pair_used.add(key)
        # bookkeeping for reattempt-style admission: the admit callback may
        # need to replay the FAILED side's problem
        self.admission_ctx = {"failed_task": failed.task_id, "failed_attempt": failed.attempt_id}
        prompt = CONTRAST_TEMPLATE.format(
            bad_outcome=bad_desc or failed.outcome_desc,
            good_outcome=good_desc or succeeded.outcome_desc,
            wrong_prompt=failed.task_prompt,
            wrong_trace=skeleton(failed, strip_creative=self.strip),
            right_prompt=succeeded.task_prompt,
            right_trace=skeleton(succeeded, strip_creative=self.strip),
            num_lessons=NUM_LESSONS,
            max_words=MAX_WORDS,
        )
        self.calls["reflection"] += 1
        text = self.llm(prompt, tag="reflection") or ""
        cands = parse_reflection(text, categorize=True, max_lessons=NUM_LESSONS, hygiene=True)
        self.log(
            {
                "type": "reflection",
                "era": era,
                "failed": failed.attempt_id,
                "succeeded": succeeded.attempt_id,
                "n_candidates": len(cands),
                "raw_len": len(text),
            }
        )
        for lesson, label in cands:  # parse_reflection returns (text, label) tuples
            ok, reason, _ = accept_lesson_ex(lesson, label, max_length=MAX_WORDS, junk_filter=True)
            if not ok:
                self.log(
                    {"type": "candidate", "lesson": lesson, "verdict": "filtered", "reason": reason}
                )
                continue
            norm = re.sub(r"\W+", " ", lesson.lower()).strip()
            if any(
                re.sub(r"\W+", " ", l["lesson"].lower()).strip() == norm for l in self.book.lessons
            ):
                self.log({"type": "candidate", "lesson": lesson, "verdict": "duplicate"})
                continue  # dedup BEFORE admission — never spend sandbox budget on dupes
            self.calls["admission"] += 1
            admitted, info = self.admit(lesson, label)
            row = {
                "type": "candidate",
                "lesson": lesson,
                "label": label,
                "verdict": "admitted" if admitted else "rejected",
                "era": era,
                **info,
            }
            if admitted:
                lid = self.book.add(lesson, label, {"era": era, "src": key})
                row["lesson_id"] = lid
                row["verdict"] = "admitted" if lid else "duplicate"
            self.log(row)

    # -- persistence ---------------------------------------------------------

    def to_json(self):
        return {
            "book": self.book.to_json(),
            "pair_used": sorted(self.pair_used),
            "task_stats": self.task_stats,
            "calls": self.calls,
            "problems": self.problems,
            "problem_table": self.problem_table,
            "retrieval_events": self.retrieval_events,
            "attempts": [asdict(a) for a in self.attempts],
        }

    def from_json(self, d):
        self.book.from_json(d.get("book", {}))
        self.pair_used = set(tuple(p) for p in d.get("pair_used", []))
        self.task_stats = d.get("task_stats", {})
        self.calls = d.get("calls", self.calls)
        self.problems = d.get("problems", {})
        self.problem_table = {
            p: {l: list(v) for l, v in row.items()} for p, row in d.get("problem_table", {}).items()
        }
        self.retrieval_events = d.get("retrieval_events", 0)
        self.attempts = []
        for ad in d.get("attempts", []):
            steps = [Step(**s) for s in ad.pop("steps", [])]
            a = Attempt(**{k: v for k, v in ad.items() if k != "steps"})
            a.steps = steps
            self.attempts.append(a)
