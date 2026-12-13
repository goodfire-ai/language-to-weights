from typing import Optional, List, Dict, Any
from ..base import SingleTurnTask, TaskItem
import json
import math
import re
from pathlib import Path

# Imported at module level, so a missing sympy stops the run at import.
from sympy.parsing.sympy_parser import parse_expr
from reflection.single_turn_prompt_templates import (
    CONTRAST_TEMPLATE as SHARED_CONTRAST_TEMPLATE,
)

COUNTDOWN_DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "processed" / "countdown"
# mode -> (train file under training/, eval file under evaluation/). "v1-n6mul" is the split used in
# the paper: 100 train / 100 eval problems with n=6 numbers, values 1-100, targets 1000-5000, target
# > sum of the numbers.
COUNTDOWN_MODE_FILES = {
    "v1-n6mul": ("countdown_train_n6mul.jsonl", "countdown_test_n6mul.jsonl"),
}

# Unicode operator/space normalization, extending the matchstick table with
# multiplication/division signs models sometimes emit.
PARSE_OPERATOR_TRANSLATION = str.maketrans(
    {
        "−": "-",
        "–": "-",
        "—": "-",
        "‑": "-",
        "‒": "-",
        "＋": "+",
        "×": "*",
        "∗": "*",
        "･": "*",
        "⋅": "*",
        "·": "*",
        "÷": "/",
        "⁄": "/",
        "∕": "/",
    }
)
PARSE_SPACE_RE = re.compile(r"[\u00A0\u2007\u2009\u200A\u202F]")
# The countdown expression language: digits, + - * /, parentheses, whitespace.
EXPR_CHARSET_RE = re.compile(r"^[\d+\-*/().\s]+$")
# Fragments do not span lines, so an expression written twice on adjacent lines stays two
# fragments.
EXPR_FRAGMENT_RE = re.compile(r"[\d+\-*/(). \t]+")
ANSWER_ANCHOR_RE = re.compile(r"final answer\s*:?", re.IGNORECASE)

# Rules 1-4 below are VERBATIM from reasoning-gym
# 0.1.25's countdown question text (reasoning_gym/games/ countdown.py); its rule 5 ("Do
# not include any other text or formatting") is replaced by OUTPUT_INSTRUCTION's anchor
# format because CORE prompts require step-by-step reasoning plus an extractable
# final-answer anchor.
TASK_INSTRUCTION = """You are an expert problem solver. Below you will see a "countdown" arithmetic puzzle: you are given a set of source numbers and a target number, and your goal is to write an arithmetic expression that evaluates to the target. You must use every source number exactly once, and no other numbers. You may use addition (+), subtraction (-), multiplication (*), and division (/), and parentheses to group operations.

Rules for the final expression:
1. Provide your solution as a arithmetic expression (no '=' sign).
2. Do not include the target number in the expression.
3. Use '*' for multiplication.
4. Use '/' for division."""

OUTPUT_INSTRUCTION = """Please think step by step. At the end of your response, write your final answer in this format: 'Final answer: <your expression>'"""

PROMPT_TEMPLATE_NO_GUIDELINES = (
    TASK_INSTRUCTION
    + "\n\nNow here is the new puzzle that you have to solve, following the rules described above:\n{problem}\n\n"
    + OUTPUT_INSTRUCTION
    + "\n"
)

PROMPT_TEMPLATE_WITH_GUIDELINES = (
    TASK_INSTRUCTION
    + "\n\nBefore you begin, here are your past reflections on the most helpful strategies and patterns that could be applied to solve similar tasks:\n{guidelines}"
    + "\n\nNow here is the new puzzle that you have to solve, following the rules described above:\n{problem}\n\n"
    + OUTPUT_INSTRUCTION
    + "\n"
)


class CountdownTask(SingleTurnTask):
    """Countdown numbers-game task over reasoning-gym-generated instances.

    The data files were generated with reasoning-gym 0.1.25; this class re-implements
    that version's countdown scorer semantics at score==1.0, so the runner environment
    does not need the package.
    """

    task_instruction = TASK_INSTRUCTION
    output_instruction = OUTPUT_INSTRUCTION

    def __init__(
        self,
        num_train_items: Optional[int] = None,
        num_eval_items: Optional[int] = None,
        mode: str = "v1-n6mul",
        train_file: Optional[str] = None,
        eval_file: Optional[str] = None,
    ):
        if mode not in COUNTDOWN_MODE_FILES:
            raise ValueError(
                f"Unknown countdown mode '{mode}'. Choose from {sorted(COUNTDOWN_MODE_FILES)}."
            )
        mode_train_file, mode_eval_file = COUNTDOWN_MODE_FILES[mode]
        self.mode = mode
        self.num_train_items = None if num_train_items is None else int(num_train_items)
        self.num_eval_items = None if num_eval_items is None else int(num_eval_items)
        if self.num_train_items is not None and self.num_train_items < 0:
            raise ValueError("Countdown num_train_items must be >= 0.")
        if self.num_eval_items is not None and self.num_eval_items < 0:
            raise ValueError("Countdown num_eval_items must be >= 0.")
        self.train_data_path = COUNTDOWN_DATA_ROOT / "training" / (train_file or mode_train_file)
        self.eval_data_path = COUNTDOWN_DATA_ROOT / "evaluation" / (eval_file or mode_eval_file)
        super().__init__()

    def build_dataset_summary(
        self,
        *,
        full_train_items=None,
        train_items=None,
        dev_items=None,
        eval_items=None,
    ):
        # Freeze the realized split composition (per-operand-count histogram)
        # into the run's config.json.
        def _hist(items):
            counts: Dict[str, int] = {}
            for it in items or []:
                key = str(it.metadata.get("type") or "unknown")
                counts[key] = counts.get(key, 0) + 1
            return dict(sorted(counts.items()))

        return {
            "mode": self.mode,
            "train_file": self.train_data_path.name,
            "eval_file": self.eval_data_path.name,
            "train_type_histogram": _hist(
                train_items if train_items is not None else full_train_items
            ),
            "eval_type_histogram": _hist(eval_items),
        }

    @property
    def name(self) -> str:
        return "countdown"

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
        """Extract the final expression from the raw model output.

        Prefers the last 'Final answer:' anchor; falls back to the last
        expression-shaped fragment (has a digit and an operator) in the text.
        Returned string is unicode-normalized with whitespace collapsed —
        always a substring of the final text up to that normalization.
        """
        text = PARSE_SPACE_RE.sub(" ", full_text.translate(PARSE_OPERATOR_TRANSLATION))
        anchors = list(ANSWER_ANCHOR_RE.finditer(text))
        if anchors:
            segment = text[anchors[-1].end() :].lstrip()
            # answer is on the anchor line; tolerate wrapping quotes/backticks
            segment = segment.split("\n", 1)[0].strip().strip("`'\"*$")
            fragments = [f for f in EXPR_FRAGMENT_RE.findall(segment) if _is_expression_like(f)]
            if fragments:
                return _finalize_expression(max(fragments, key=len))
        fragments = [f for f in EXPR_FRAGMENT_RE.findall(text) if _is_expression_like(f)]
        if fragments:
            return _finalize_expression(fragments[-1])
        return ""

    # Stateless sympy-parse check — safe for pooled grading.
    supports_parallel_grading = True

    def evaluate(self, pred: str, all_valid_outputs: Any) -> bool:
        """reasoning-gym 0.1.25 countdown score_answer()==1.0, re-implemented.

        Mirrors upstream exactly (sympy parse_expr; used numbers = unsigned
        integer literals via r"\\d+"; multiset equality with the source
        numbers; numpy-isclose tolerance |v-t| <= 1e-6 + 1e-5*|t|), with one
        deliberate tightening: the expression must consist solely of the
        countdown expression charset (digits + - * / parens), so non-game
        constructs sympy would evaluate (e.g. sqrt(...)) are rejected. This
        only ever rejects answers upstream would accept, never the reverse.
        """
        payload = all_valid_outputs
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            payload = payload[0]
        if not isinstance(payload, dict):
            return False
        numbers = payload.get("numbers")
        target = payload.get("target")
        if not pred or not numbers or target is None:
            return False
        if len(pred) > 4096 or not EXPR_CHARSET_RE.match(pred):
            return False
        try:
            value = float(parse_expr(pred))
        except Exception:
            return False
        used = [int(tok) for tok in re.findall(r"\d+", pred)]
        if sorted(used) != sorted(int(x) for x in numbers):
            return False
        if math.isnan(value) or math.isinf(value):
            return False
        return abs(value - float(target)) <= 1e-6 + 1e-5 * abs(float(target))

    def format_reference_answer_for_prompt(self, all_valid_outputs: Any) -> Optional[str]:
        payload = all_valid_outputs if isinstance(all_valid_outputs, dict) else None
        if payload is None:
            return None
        gold = payload.get("gold_answer")
        if not gold:
            return None
        return (
            f"One valid solution: {gold} (any expression that uses every "
            "source number exactly once and evaluates to the target is correct)"
        )

    def _load_rows(self, path: str) -> List[Dict]:
        with open(path, "r") as f:
            return [json.loads(line) for line in f if line.strip()]

    @staticmethod
    def _instance_key(row: Dict) -> tuple:
        return (tuple(sorted(int(x) for x in row["numbers"])), int(row["target"]))

    def _build_task_items(self, rows: List[Dict], split: str) -> List[TaskItem]:
        items: List[TaskItem] = []
        for idx, row in enumerate(rows):
            source_id = str(row.get("id") or f"{split}_{idx}").strip()
            items.append(
                TaskItem(
                    task_item_id=f"countdown:{self.mode}:{split}:{source_id}",
                    problem=row["problem"],
                    all_valid_outputs={
                        "numbers": [int(x) for x in row["numbers"]],
                        "target": int(row["target"]),
                        "gold_answer": row.get("gold_answer"),
                    },
                    metadata={
                        "source_id": source_id,
                        "split": split,
                        "type": str(row.get("type") or ""),
                        "numbers": [int(x) for x in row["numbers"]],
                        "target": int(row["target"]),
                        "difficulty": row.get("difficulty"),
                    },
                )
            )
        return items

    def _load_data(self, path: str, split: str, limit: Optional[int]) -> List[TaskItem]:
        # Files are operand-count-balanced by construction, so a plain head-take
        # preserves per-type balance for full files; no balanced sampler needed.
        rows = self._load_rows(path)
        if limit is not None and len(rows) < limit:
            print(
                f"Warning: countdown {split} split only has {len(rows)} items; requested {limit}."
            )
        if limit is not None:
            rows = rows[:limit]
        return self._build_task_items(rows, split=split)

    def load_train_data(self) -> List[TaskItem]:
        return self._load_data(str(self.train_data_path), split="train", limit=self.num_train_items)

    def load_eval_data(self) -> List[TaskItem]:
        items = self._load_data(str(self.eval_data_path), split="eval", limit=self.num_eval_items)
        # Leakage guard: identity is the instance key
        # (sorted numbers multiset, target) — number order is presentation.
        train_keys = {self._instance_key(r) for r in self._load_rows(str(self.train_data_path))}
        leaked = [
            it.task_item_id
            for it in items
            if (tuple(sorted(it.metadata["numbers"])), it.metadata["target"]) in train_keys
        ]
        if leaked:
            raise ValueError(
                f"Countdown train/eval leakage: {len(leaked)} eval instances are in "
                f"the train pool {self.train_data_path.name} (mode={self.mode!r}), "
                f"e.g. {leaked[:3]!r}"
            )
        return items


def _is_expression_like(fragment: str) -> bool:
    return bool(re.search(r"\d", fragment)) and bool(re.search(r"[+\-*/]", fragment))


def _finalize_expression(fragment: str) -> str:
    # Collapse whitespace and drop trailing sentence punctuation ("... - 44.")
    # — no valid countdown expression ends in '.', ',' or an operator-less dot,
    # but models routinely end the answer line with one.
    return " ".join(fragment.split()).rstrip(" .,")
