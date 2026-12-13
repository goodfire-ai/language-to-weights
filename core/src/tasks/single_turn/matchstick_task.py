from typing import Optional, List, Dict
from ..base import SingleTurnTask, TaskItem
import json
import re
from pathlib import Path
from reflection.single_turn_prompt_templates import (
    CONTRAST_TEMPLATE as SHARED_CONTRAST_TEMPLATE,
)

MATCHSTICK_DATASET_ROOTS = {
    "default": Path(__file__).resolve().parents[3] / "data" / "processed" / "matchstick",
}
# mode -> (train pool under <root>/training/, eval set under <root>/evaluation/). "default" is the
# 100/100 split used in the paper.
MATCHSTICK_MODE_FILES = {
    "default": ("matchstick_train.jsonl", "matchstick_test.jsonl"),
    "expanded": ("matchstick_train.jsonl", "matchstick_test_500.jsonl"),
    "expanded-train": ("matchstick_train_500.jsonl", "matchstick_test.jsonl"),
    "L": ("matchstick_train_L.jsonl", "matchstick_test_L400.jsonl"),
}
PARSE_OPERATOR_TRANSLATION = str.maketrans(
    {
        "−": "-",
        "–": "-",
        "—": "-",
        "‑": "-",
        "‒": "-",
        "＋": "+",
        "＝": "=",
    }
)
PARSE_SPACE_RE = re.compile(r"[\u00A0\u2007\u2009\u200A\u202F]")

TASK_INSTRUCTION = """You are an expert problem solver. Below you will see a task, which involves correcting an arithmetic equation composed of Roman numerals. In this task, Roman numerals follow their standard notation, such that I = 1, V = 5, X = 10, etc. The numerals also follow the standard rules for combinations, such that III = 3, VI = 6, and IX = 9. The operators in the equation are +, -, and =, and they follow the standard rules of arithmetic.\n\nImagine that each number and operator in the equation that you will see is made of matchsticks. For example:\n- 'I' is composed of one vertical matchstick.\n- 'II' is composed of two vertical matchsticks, stacked side by side.\n- 'X' is composed of two matchsticks, which are crossed diagonally.\n- '=' is composed of two horizontal matchsticks stacked on top of each other.\n\nThe equation you will see below will be incorrect. That is, it will not represent a valid equality. Your goal is to move exactly one matchstick and no more, to make the equation valid.\n\nImportant constraints: You cannot simply remove a matchstick; you must relocate it to form a valid Roman numeral or operator in the equation. Moreover, you cannot simply add a matchstick to the equality sign to form '≠'. Lastly, an angled stick is not the same as a vertical stick: for example, if you take a stick away from X or V, the remaining stick won't be a valid I.\n\nHere is an example problem: I = VI - III\nThe solution is: I = IV - III"""

OUTPUT_INSTRUCTION = """Please think step by step. At the end of your response, write your final answer in this format: 'Correct version of the equation: <your solution>'"""

PROMPT_TEMPLATE_NO_GUIDELINES = (
    TASK_INSTRUCTION
    + "\n\nNow here is the new equation that you have to correct, following the rules described above:\n{problem}\n\n"
    + OUTPUT_INSTRUCTION
    + "\n"
)

PROMPT_TEMPLATE_WITH_GUIDELINES = (
    TASK_INSTRUCTION
    + "\n\nBefore you begin, here are your past reflections on the most helpful strategies and patterns that could be applied to solve similar tasks:\n{guidelines}"
    + "\n\nNow here is the new equation that you have to correct, following the rules described above:\n{problem}\n\n"
    + OUTPUT_INSTRUCTION
    + "\n"
)


def _allocate_balanced_counts_by_key(
    capacities: Dict[str, int],
    *,
    target_total: int,
    ordered_keys: List[str],
) -> Dict[str, int]:
    if target_total < 0:
        raise ValueError("target_total must be >= 0")
    total_capacity = sum(capacities.values())
    if target_total > total_capacity:
        target_total = total_capacity

    quotas = {key: 0 for key in ordered_keys}
    remaining = target_total
    while remaining > 0:
        progressed = False
        for key in ordered_keys:
            if quotas[key] >= capacities.get(key, 0):
                continue
            quotas[key] += 1
            remaining -= 1
            progressed = True
            if remaining == 0:
                break
        if not progressed:
            break
    return quotas


def _select_balanced_rows_by_type(rows: List[Dict], *, target_total: Optional[int]) -> List[Dict]:
    if target_total is None:
        return list(rows)
    if target_total <= 0 or not rows:
        return []
    if target_total >= len(rows):
        return list(rows)

    rows_by_type: Dict[str, List[Dict]] = {}
    ordered_types: List[str] = []
    for row in rows:
        type_key = str(row.get("type") or "").strip() or "unknown"
        if type_key not in rows_by_type:
            rows_by_type[type_key] = []
            ordered_types.append(type_key)
        rows_by_type[type_key].append(row)

    quotas = _allocate_balanced_counts_by_key(
        {type_key: len(type_rows) for type_key, type_rows in rows_by_type.items()},
        target_total=target_total,
        ordered_keys=ordered_types,
    )

    remaining_by_type = dict(quotas)
    selected_rows: List[Dict] = []
    for row in rows:
        type_key = str(row.get("type") or "").strip() or "unknown"
        remaining = remaining_by_type.get(type_key, 0)
        if remaining <= 0:
            continue
        selected_rows.append(row)
        remaining_by_type[type_key] = remaining - 1
        if len(selected_rows) >= target_total:
            break
    return selected_rows


class MatchstickTask(SingleTurnTask):
    """
    Task class for matchstick arithmetic problems.
    """

    task_instruction = TASK_INSTRUCTION
    output_instruction = OUTPUT_INSTRUCTION

    def __init__(
        self,
        dataset: str = "default",
        num_train_items: Optional[int] = 10,
        num_eval_items: Optional[int] = 40,
        mode: str = "default",
        train_file: Optional[str] = None,
        eval_file: Optional[str] = None,
    ):
        if dataset not in MATCHSTICK_DATASET_ROOTS:
            raise ValueError(
                f"Unknown matchstick dataset '{dataset}'. "
                f"Choose from {sorted(MATCHSTICK_DATASET_ROOTS)}."
            )
        if mode not in MATCHSTICK_MODE_FILES:
            raise ValueError(
                f"Unknown matchstick mode '{mode}'. Choose from {sorted(MATCHSTICK_MODE_FILES)}."
            )
        mode_train_file, mode_eval_file = MATCHSTICK_MODE_FILES[mode]
        if train_file is None:
            train_file = mode_train_file
        if eval_file is None:
            eval_file = mode_eval_file
        self.mode = mode
        self.dataset = dataset
        self.num_train_items = None if num_train_items is None else int(num_train_items)
        self.num_eval_items = None if num_eval_items is None else int(num_eval_items)
        if self.num_train_items is not None and self.num_train_items < 0:
            raise ValueError("Matchstick num_train_items must be >= 0.")
        if self.num_eval_items is not None and self.num_eval_items < 0:
            raise ValueError("Matchstick num_eval_items must be >= 0.")
        data_root = MATCHSTICK_DATASET_ROOTS[dataset]
        # Train and eval files selected via `mode` (see MATCHSTICK_MODE_FILES);
        # `train_file` overrides the train file only.
        self.train_data_path = data_root / "training" / train_file
        self.eval_data_path = data_root / "evaluation" / eval_file
        super().__init__()

    @property
    def name(self) -> str:
        return "matchstick"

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

    def parse_answer(self, full_text: str) -> str:
        """
        Extract the final answer from the LLM response.
        Looks for the phrase 'Correct version of the equation:' and extracts what follows.
        """
        full_text = PARSE_SPACE_RE.sub(" ", full_text.translate(PARSE_OPERATOR_TRANSLATION))
        last_idx = full_text.lower().rfind("correct version of the equation")
        search_text = full_text[last_idx:] if last_idx != -1 else full_text
        matches = re.finditer(
            r"Correct version of the equation:\s*([IVXLCDM]+(?:\s*[\+\-\=≠]\s*[IVXLCDM]+)+)",
            search_text,
            re.IGNORECASE | re.DOTALL,
        )
        matches = list(matches)
        if matches:
            eq = matches[-1].group(1).strip()
        else:
            # Fallback: regex to extract last likely equation
            pattern = r"([IVXLCDM]+(?:\s*[\+\-\=≠]\s*[IVXLCDM]+)+)"
            matches = re.findall(pattern, search_text)
            eq = matches[-1].strip() if matches else ""

        # Normalize operator spacing
        eq = re.sub(r"\s*([\+\-\=≠])\s*", r" \1 ", eq).strip()
        return eq if eq else ""

    # Stateless string-normalization check — safe for pooled grading.
    supports_parallel_grading = True

    def evaluate(self, pred: str, all_valid_outputs: List[str]) -> bool:
        if not all_valid_outputs:
            return False
        pred_norm = " ".join(pred.upper().split())
        for valid in all_valid_outputs:
            valid_norm = " ".join(valid.upper().split())
            if pred_norm == valid_norm:
                return True
        return False

    def _load_rows(self, path: str) -> List[Dict]:
        with open(path, "r") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _build_task_items(self, rows: List[Dict], split: str) -> List[TaskItem]:
        items: List[TaskItem] = []
        for idx, ex in enumerate(rows):
            raw_source_id = ex.get("id")
            source_id = str(raw_source_id).strip() if raw_source_id is not None else ""
            if not source_id:
                source_id = f"{split}_{idx}"
            metadata = {
                "source_id": source_id,
                "dataset": self.dataset,
                "split": split,
            }
            raw_type = ex.get("type")
            type_name = str(raw_type).strip() if raw_type is not None else ""
            if type_name:
                metadata["type"] = type_name
            items.append(
                TaskItem(
                    task_item_id=f"matchstick:{self.dataset}:{split}:{source_id}",
                    problem=ex["problem"],
                    all_valid_outputs=ex.get("all_valid_outputs", []),
                    metadata=metadata,
                )
            )
        return items

    def _load_data(self, path: str, split: str) -> List[TaskItem]:
        """
        Load a list of task examples from a .jsonl file.
        Each line should be a dict with at least `input` and `outputs` fields.
        """
        rows = self._load_rows(path)
        if split == "train":
            selected_rows = _select_balanced_rows_by_type(rows, target_total=self.num_train_items)
            if self.num_train_items is not None and len(selected_rows) < self.num_train_items:
                print(
                    f"Warning: Not enough Matchstick training items found for dataset={self.dataset}. "
                    f"Using {len(selected_rows)} instead of {self.num_train_items}"
                )
            return self._build_task_items(selected_rows, split=split)
        items = self._build_task_items(rows, split=split)
        if self.num_eval_items is None:
            return items
        if len(items) < self.num_eval_items:
            print(
                f"Warning: Matchstick {split} split only has {len(items)} items; "
                f"requested {self.num_eval_items}."
            )
        return items[: min(self.num_eval_items, len(items))]

    def load_train_data(self) -> List[TaskItem]:
        return self._load_data(str(self.train_data_path), split="train")

    def load_eval_data(self) -> List[TaskItem]:
        items = self._load_data(str(self.eval_data_path), split="eval")
        # Leakage guard: no eval problem may appear in the configured train pool,
        # whatever combination of mode / train_file override is in effect.
        train_problems = {row["problem"] for row in self._load_rows(str(self.train_data_path))}
        leaked = [it.problem for it in items if it.problem in train_problems]
        if leaked:
            raise ValueError(
                f"Matchstick train/eval leakage: {len(leaked)} eval problems are in "
                f"the train pool {self.train_data_path.name} (mode={self.mode!r}), "
                f"e.g. {leaked[:3]!r}"
            )
        return items
