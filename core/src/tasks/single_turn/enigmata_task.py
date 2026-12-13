from typing import Any, Dict, List, Optional
from pathlib import Path
import json
import sys

from ..base import SingleTurnTask, TaskItem
from reflection.single_turn_prompt_templates import (
    CONTRAST_TEMPLATE as SHARED_CONTRAST_TEMPLATE,
)

# Domain: Enigmata puzzle suite. One generic task parameterized by subtask: the dataset prompt is
# used verbatim, and grading is the upstream rule-based verifier called on the text the runner
# passes in, which is the model's reasoning followed by its final answer. Frozen splits live
# under data/processed/enigmata/<subtask>/. The paper uses big_bench_symbolic with train.jsonl /
# eval.jsonl.

ENIGMATA_DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "processed" / "enigmata"
_VENDOR = Path(__file__).resolve().parents[3] / "enigmata" / "vendor" / "Enigmata"

_SUBTASKS = (
    "big_bench_symbolic",
    "hamiltonian_path",
    "hamiltonian_cycle",
    "car_painting",
    "knights_and_knaves",
    "stack_permutation",
    "hitori",
)

# Guidelines block worded exactly like the other single-turn tasks; the bare prompt is the dataset
# prompt unchanged.
_GUIDELINES_PREFIX = (
    "Before you begin, here are your past reflections on the most helpful "
    "strategies and patterns that could be applied to solve similar tasks:\n"
    "{guidelines}\n\n"
)


def _vendor_verify(subtask: str):
    if str(_VENDOR) not in sys.path:
        sys.path.insert(0, str(_VENDOR))
    from importlib import import_module

    return import_module(f"verifiable_tasks.tasks.{subtask}.verifier").verify


class EnigmataTask(SingleTurnTask):
    """Generic single-turn Enigmata puzzle task (vendored verifier grading)."""

    output_instruction = (
        "Conclude with your final answer inside a ``` code block, in the exact "
        "format the task statement requests."
    )

    def __init__(
        self,
        subtask: str,
        num_train_items: Optional[int] = None,
        num_eval_items: Optional[int] = None,
        train_file: Optional[str] = None,
        eval_file: Optional[str] = None,
    ):
        if subtask not in _SUBTASKS:
            raise ValueError(f"unknown enigmata subtask {subtask!r}; one of {_SUBTASKS}")
        self.subtask = subtask
        self._verify = _vendor_verify(subtask)
        self.num_train_items = None if num_train_items is None else int(num_train_items)
        self.num_eval_items = None if num_eval_items is None else int(num_eval_items)
        for lbl, v in (
            ("num_train_items", self.num_train_items),
            ("num_eval_items", self.num_eval_items),
        ):
            if v is not None and v < 0:
                raise ValueError(f"enigmata {lbl} must be >= 0.")

        def _resolve(name: str) -> Path:
            p = Path(name)
            return p if p.is_absolute() else ENIGMATA_DATA_ROOT / subtask / name

        self.train_data_path = _resolve(train_file or "train.jsonl")
        self.eval_data_path = _resolve(eval_file or "eval.jsonl")
        super().__init__()

    @property
    def name(self) -> str:
        return f"enigmata_{self.subtask}"

    @property
    def task_instruction(self) -> str:  # used in reflection scaffolding only
        return (
            f"Solve the {self.subtask.replace('_', ' ')} puzzle exactly as "
            "specified in the task statement, and give the final answer inside "
            "a ``` code block in the requested format."
        )

    def build_solve_prompt(self, problem: str, guidelines: Optional[str]) -> str:
        # problem == the vendored dataset prompt VERBATIM (baseline parity).
        if guidelines:
            return _GUIDELINES_PREFIX.format(guidelines=guidelines) + problem
        return problem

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
        # The vendored verifier does its own extraction (last ``` code block), so the text is
        # passed through unchanged.
        return full_text or ""

    # Vendored verifier is imported at instance construction (not picklable
    # across grade-pool workers by contract) — grade inline; it is ms-fast.
    supports_parallel_grading = False

    def evaluate(self, pred: str, all_valid_outputs: Any) -> bool:
        # all_valid_outputs = [{"answer": ..., "meta": ...}] (single element).
        if not all_valid_outputs:
            return False
        ref = all_valid_outputs[0]
        try:
            return bool(self._verify(pred or "", ref["answer"], ref["meta"]))
        except Exception:
            return False

    def format_reference_answer_for_prompt(self, all_valid_outputs: Any) -> Optional[str]:
        if not all_valid_outputs:
            return None
        ans = all_valid_outputs[0].get("answer")
        s = ans if isinstance(ans, str) else json.dumps(ans)
        return s if len(s) <= 2000 else s[:2000]

    def _load_rows(self, path: Path) -> List[Dict]:
        with open(path, "r") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _build_task_items(self, rows: List[Dict], split: str) -> List[TaskItem]:
        items: List[TaskItem] = []
        for idx, ex in enumerate(rows):
            meta = ex["meta"]
            if isinstance(meta, str):
                meta = json.loads(meta)
            source_id = str((meta or {}).get("id") or f"{split}_{idx}").strip()
            items.append(
                TaskItem(
                    task_item_id=f"enigmata:{self.subtask}:{split}:{source_id}",
                    problem=ex["prompt"],
                    all_valid_outputs=[{"answer": ex["answer"], "meta": meta}],
                    metadata={
                        "source_id": source_id,
                        "dataset": f"enigmata_{self.subtask}",
                        "split": split,
                        "difficulty_level": str((meta or {}).get("difficulty_level", "")),
                    },
                )
            )
        return items

    def _truncate(self, items: List[TaskItem], limit: Optional[int], split: str) -> List[TaskItem]:
        if limit is None:
            return items
        if len(items) < limit:
            print(
                f"Warning: enigmata/{self.subtask} {split} split only has "
                f"{len(items)} items; requested {limit}."
            )
        return items[: min(limit, len(items))]

    def load_train_data(self) -> List[TaskItem]:
        items = self._build_task_items(self._load_rows(self.train_data_path), split="train")
        return self._truncate(items, self.num_train_items, "train")

    def load_eval_data(self) -> List[TaskItem]:
        items = self._build_task_items(self._load_rows(self.eval_data_path), split="eval")
        items = self._truncate(items, self.num_eval_items, "eval")
        train_prompts = {r["prompt"] for r in self._load_rows(self.train_data_path)}
        leaked = [it.task_item_id for it in items if it.problem in train_prompts]
        if leaked:
            raise ValueError(
                f"enigmata/{self.subtask} train/eval leakage: {len(leaked)} eval "
                f"prompts appear in the train pool, e.g. {leaked[:3]!r}"
            )
        return items
