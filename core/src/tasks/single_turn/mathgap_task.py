import json
import re
import random
from pathlib import Path
from typing import List, Optional

from reflection.single_turn_prompt_templates import (
    CONTRAST_TEMPLATE as SHARED_CONTRAST_TEMPLATE,
)

from ..base import SingleTurnTask, TaskItem


random.seed(0)


DATA_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "processed" / "mathgap" / "reasoning.json"
)

OUTPUT_FORMATS = [
    "<answer>A, B, C, or D</answer>",
    "The final answer is $\\boxed{#your answer}$.",
    "The word appears #your answer# times.",
    "The character appears #your answer# times.",
    "The words appear [ your answer for the first word , your answer for the second word , ... ] times.",
]  # These are provided directly by the source dataset


PROMPT_TEMPLATE_NO_GUIDELINES = """{problem}"""

# Prompt templates
PROMPT_TEMPLATE_WITH_GUIDELINES = """Before you begin, here are your past reflections on the most helpful strategies and patterns that could be applied to solve similar tasks:
{guidelines}

Now here is the task:
{problem}"""


class MathgapTask(SingleTurnTask):
    """
    Task class for the Mathgap reasoning task.
    """

    def __init__(self, num_train_items: int = 10, num_eval_items: int = 40):
        self.task_type = "mathgap"
        self.num_train_items = num_train_items
        self.num_eval_items = num_eval_items
        self._cached_train_data = []
        self._cached_eval_data = []
        self._prepare_data()

        super().__init__()

    @property
    def name(self) -> str:
        return "mathgap"

    def build_solve_prompt(self, problem: str, guidelines: Optional[str]) -> str:
        if guidelines:
            return PROMPT_TEMPLATE_WITH_GUIDELINES.format(guidelines=guidelines, problem=problem)
        else:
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

    @staticmethod
    def _clean_candidate_answer(text: str) -> str:
        candidate = (text or "").strip()
        if not candidate:
            return ""
        candidate = candidate.strip("`").strip()
        if candidate.startswith("<answer>"):
            candidate = candidate[len("<answer>") :].strip()
        if candidate.endswith("</answer>"):
            candidate = candidate[: -len("</answer>")].strip()
        candidate = candidate.split("```", 1)[0].strip()
        candidate = candidate.rstrip(".").strip()
        return candidate

    def parse_answer(self, full_text: str) -> str:
        """
        Extract the final answer from the LLM response.
        Looks for a regex match for each of the formats in OUTPUT_FORMATS,
        and then returns the matching your_answer substring.
        """
        # Derived from OUTPUT_FORMATS
        patterns = [
            r"<answer>\s*(.*?)\s*</answer>",
            r"<answer>\s*([^\n<]+)",
            r"The final answer is\s*\$?\\boxed\{(.*?)\}\$?\.?",
            r"The word appears (.*?) times\.?",
            r"The character appears (.*?) times\.?",
            r"The words appear (\[.*?\]) times\.?",
            r"(?:final answer|answer)\s*[:=-]\s*([A-D]|\d+(?:\.\d+)?|\[.*?\])",
        ]

        best_match = ""
        max_idx = -1

        for pattern in patterns:
            for match in re.finditer(pattern, full_text, re.IGNORECASE | re.DOTALL):
                if match.start() > max_idx:
                    max_idx = match.start()
                    best_match = self._clean_candidate_answer(match.group(1))

        if best_match:
            return best_match

        for line in reversed(full_text.splitlines()):
            candidate = self._clean_candidate_answer(line)
            if not candidate:
                continue
            if re.fullmatch(r"[A-D]", candidate, re.IGNORECASE):
                return candidate.upper()
            if re.fullmatch(r"\d+(?:\.\d+)?", candidate):
                return candidate
            if candidate.startswith("[") and candidate.endswith("]"):
                return candidate

        return ""

    def evaluate(self, pred: str, all_valid_outputs: List[str]) -> bool:
        if not all_valid_outputs:
            return False
        pred_norm = " ".join(str(pred).upper().split())
        for valid in all_valid_outputs:
            valid_norm = " ".join(str(valid).upper().split())
            if pred_norm == valid_norm:
                return True
        return False

    def _prepare_data(self):
        """
        Build a deterministic, disjoint train/eval split once per task instance.
        """
        with open(DATA_PATH, "r") as f:
            data = json.load(f)
        if self.task_type != "all":
            data = [item for item in data if item["task"] == self.task_type]

        # Local RNG keeps split deterministic without mutating global random state.
        rng = random.Random(0)
        rng.shuffle(data)

        train_sample = data[: self.num_train_items]
        eval_sample = data[self.num_train_items : self.num_train_items + self.num_eval_items]

        if len(eval_sample) < self.num_eval_items:
            print(
                f"Warning: Not enough evaluation items found. Using {len(eval_sample)} instead of {self.num_eval_items}"
            )

        self._cached_train_data = [
            TaskItem(
                task_item_id=item["custom_id"],
                problem=item["input"],
                all_valid_outputs=[item["text_target"]],
            )
            for item in train_sample
        ]
        self._cached_eval_data = [
            TaskItem(
                task_item_id=item["custom_id"],
                problem=item["input"],
                all_valid_outputs=[item["text_target"]],
            )
            for item in eval_sample
        ]

    def load_train_data(self) -> List[TaskItem]:
        return self._cached_train_data

    def load_eval_data(self) -> List[TaskItem]:
        return self._cached_eval_data
