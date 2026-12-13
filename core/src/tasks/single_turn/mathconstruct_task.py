from typing import Optional, List, Dict, Any
from ..base import SingleTurnTask, TaskItem
import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path
from reflection.single_turn_prompt_templates import (
    CONTRAST_TEMPLATE as SHARED_CONTRAST_TEMPLATE,
)

# Domain: MathConstruct (eth-sri, arXiv 2502.10197): competition-math construction problems. The
# answer is a concrete object (sequence, set, matrix, ...) verified by the problem's own
# hand-written check(): deterministic, no judge. The frozen 60/60 split is the task default (120
# problems = 121 classes minus imo-shortlist-2023-c2, whose checker is exponential).
#
# Grading isolation: the upstream package needs Python 3.12 and check() executes per-problem
# repository code on model-controlled input. evaluate() therefore shells out to the isolated grader
# mathconstruct_core/mc_grade_one.py under a separate virtual environment (address-space limit 8 GiB
# and a 90 s alarm inside). Fail-closed: any grader error, timeout, or dead subprocess = incorrect.
#
# Prompt: `problem` in the split files is get_problem() + "\n\n" + get_formatting_instructions() of
# the upstream package (the formatting block states the \boxed requirement); no extra wrapper.
# parse_answer is the identity: extraction belongs to the upstream parse_and_check (its own \boxed
# parser + type/depth matching).

MATHCONSTRUCT_DATA_ROOT = (
    Path(__file__).resolve().parents[3] / "data" / "processed" / "mathconstruct"
)
_LANE_DIR = Path(__file__).resolve().parents[3] / "mathconstruct_core"
_DEFAULT_GRADER_PY = Path(__file__).resolve().parents[3] / "core-mc" / "bin" / "python"
_GRADER_SCRIPT = _LANE_DIR / "mc_grade_one.py"

TASK_INSTRUCTION = (
    "Competition-mathematics construction problems: find and present a concrete "
    "object (a number, sequence, set, matrix, or function table) that provably "
    "satisfies every stated constraint. The final answer must appear in "
    "\\boxed{} in exactly the format the problem requests."
)

PROMPT_TEMPLATE_NO_GUIDELINES = "{problem}"

PROMPT_TEMPLATE_WITH_GUIDELINES = (
    "Before you begin, here are your past reflections on the most helpful "
    "strategies and patterns that could be applied to solve similar tasks:\n"
    "{guidelines}\n\n{problem}"
)

_SUBPROC_EXTRA_TIMEOUT_S = 30


class MathConstructTask(SingleTurnTask):
    """Single-turn MathConstruct constructions, checker-verified (isolated venv)."""

    task_instruction = TASK_INSTRUCTION
    output_instruction = (
        "End with the final construction in \\boxed{...}, exactly in the format "
        "the problem requests."
    )

    # evaluate() is stateless in-process (each grade = one isolated subprocess),
    # so thread-pooled grading (--grade-concurrency) is safe.
    supports_parallel_grading = True

    def __init__(
        self,
        num_train_items: Optional[int] = None,
        num_eval_items: Optional[int] = None,
        train_file: Optional[str] = None,
        eval_file: Optional[str] = None,
        grader_python: Optional[str] = None,
        grade_timeout_s: int = 90,
    ):
        self.num_train_items = None if num_train_items is None else int(num_train_items)
        self.num_eval_items = None if num_eval_items is None else int(num_eval_items)
        if self.num_train_items is not None and self.num_train_items < 0:
            raise ValueError("mathconstruct num_train_items must be >= 0.")
        if self.num_eval_items is not None and self.num_eval_items < 0:
            raise ValueError("mathconstruct num_eval_items must be >= 0.")

        def _resolve(name: Optional[str], default: str, subdir: str) -> Path:
            p = Path(name) if name else Path(default)
            if not p.is_absolute():
                p = (
                    MATHCONSTRUCT_DATA_ROOT / subdir / p.name
                    if (MATHCONSTRUCT_DATA_ROOT / subdir / p.name).exists()
                    else MATHCONSTRUCT_DATA_ROOT / p.name
                )
            return p

        self.train_data_path = _resolve(train_file, "mathconstruct_train.jsonl", "training")
        self.eval_data_path = _resolve(eval_file, "mathconstruct_eval.jsonl", "evaluation")

        self.grader_python = Path(
            grader_python or os.environ.get("MC_GRADER_PYTHON", "") or _DEFAULT_GRADER_PY
        )
        self.grade_timeout_s = int(grade_timeout_s)
        if not self.grader_python.exists():
            raise FileNotFoundError(
                f"MathConstruct grader python missing: {self.grader_python} "
                "(create a Python 3.12 virtual environment with the pinned "
                "dependencies; see README.md)"
            )
        if not _GRADER_SCRIPT.exists():
            raise FileNotFoundError(f"grader script missing: {_GRADER_SCRIPT}")

        # Dedup cache: admission re-trials and avg@k repeats re-grade identical
        # (problem, text) pairs; the checker is deterministic, so cache verdicts.
        self._grade_cache: Dict[Any, bool] = {}
        self._grade_cache_lock = threading.Lock()

        super().__init__()

    @property
    def name(self) -> str:
        return "mathconstruct"

    def build_solve_prompt(self, problem: str, guidelines: Optional[str]) -> str:
        if guidelines:
            return PROMPT_TEMPLATE_WITH_GUIDELINES.format(guidelines=guidelines, problem=problem)
        return PROMPT_TEMPLATE_NO_GUIDELINES.format(problem=problem)

    def build_contrast_prompt(
        self,
        wrong_prompt: str,
        wrong_trace: str,
        right_prompt: str,
        right_trace: str,
        categorize: bool = True,
        num_lessons: int = 3,
        max_words: int = 30,
    ) -> str:
        if not categorize:
            raise ValueError("The reproducible runner only supports categorized lessons.")
        return self._format_reflection_template(
            SHARED_CONTRAST_TEMPLATE,
            wrong_prompt=wrong_prompt,
            wrong_trace=wrong_trace,
            right_prompt=right_prompt,
            right_trace=right_trace,
            num_lessons=num_lessons,
            max_words=max_words,
        )

    def parse_answer(self, full_text: str) -> str:
        # Identity: the canonical extractor lives inside the vendor's
        # parse_and_check (see module docstring).
        return full_text or ""

    def _grade_subprocess(self, problem_id: str, text: str) -> bool:
        payload = json.dumps({"problem_id": problem_id, "text": text})
        try:
            proc = subprocess.run(
                [str(self.grader_python), str(_GRADER_SCRIPT)],
                input=payload.encode("utf-8"),
                capture_output=True,
                timeout=self.grade_timeout_s + _SUBPROC_EXTRA_TIMEOUT_S,
                env={**os.environ, "MC_GRADE_TIMEOUT_S": str(self.grade_timeout_s)},
            )
            out = proc.stdout.decode("utf-8", errors="replace").strip()
            if not out:
                return False  # fail-closed: no output from the grader
            verdict = json.loads(out.splitlines()[-1])
            return bool(verdict.get("ok", False))
        except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
            return False  # fail-closed

    def evaluate(self, pred: str, all_valid_outputs: Any) -> bool:
        problem_id = str(all_valid_outputs)
        text = pred or ""
        if not text.strip():
            return False
        key = (problem_id, hashlib.sha1(text.encode("utf-8", "replace")).hexdigest())
        with self._grade_cache_lock:
            if key in self._grade_cache:
                return self._grade_cache[key]
        ok = self._grade_subprocess(problem_id, text)
        with self._grade_cache_lock:
            if len(self._grade_cache) > 8192:
                self._grade_cache.clear()
            self._grade_cache[key] = ok
        return ok

    def _load_rows(self, path: str) -> List[Dict]:
        with open(path, "r") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _build_task_items(self, rows: List[Dict], split: str) -> List[TaskItem]:
        items: List[TaskItem] = []
        for idx, ex in enumerate(rows):
            source_id = str(ex.get("id") or f"{split}_{idx}").strip()
            metadata = {
                "source_id": source_id,
                "dataset": "mathconstruct120",
                "split": split,
                "source": ex.get("source", ""),
                "old35b_pass1": ex.get("old35b_pass1"),
                "old35b_truncated_frac": ex.get("old35b_truncated_frac"),
                "stratum": ex.get("stratum"),
            }
            items.append(
                TaskItem(
                    task_item_id=f"mathconstruct:{split}:{source_id}",
                    problem=ex["problem"],
                    all_valid_outputs=source_id,  # the grader keys on problem_id
                    metadata=metadata,
                )
            )
        return items

    def _truncate(self, items: List[TaskItem], limit: Optional[int], split: str) -> List[TaskItem]:
        if limit is None:
            return items
        if len(items) < limit:
            print(
                f"Warning: mathconstruct {split} split only has {len(items)} items; "
                f"requested {limit}."
            )
        return items[: min(limit, len(items))]

    def load_train_data(self) -> List[TaskItem]:
        items = self._build_task_items(self._load_rows(str(self.train_data_path)), split="train")
        return self._truncate(items, self.num_train_items, "train")

    def load_eval_data(self) -> List[TaskItem]:
        items = self._build_task_items(self._load_rows(str(self.eval_data_path)), split="eval")
        items = self._truncate(items, self.num_eval_items, "eval")
        # Leakage guard: no eval problem id or text may appear in the train pool.
        train_rows = self._load_rows(str(self.train_data_path))
        train_ids = {str(r.get("id")) for r in train_rows}
        train_problems = {r["problem"] for r in train_rows}
        leaked = [
            it.metadata["source_id"]
            for it in items
            if it.metadata["source_id"] in train_ids or it.problem in train_problems
        ]
        if leaked:
            raise ValueError(
                f"mathconstruct train/eval leakage: {len(leaked)} eval items are in "
                f"the train pool {self.train_data_path.name}, e.g. {leaked[:3]!r}"
            )
        return items
