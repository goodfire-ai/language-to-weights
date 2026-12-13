from typing import Optional, List, Dict
from ..base import SingleTurnTask, TaskItem
import json
import re
from pathlib import Path
from reflection.single_turn_prompt_templates import (
    CONTRAST_TEMPLATE as SHARED_CONTRAST_TEMPLATE,
)

# Base class of the Chess960 task. problem = FEN string; all_valid_outputs = [the unique best
# move in 4-char UCI], graded by normalized exact string match.

CHESS_DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "processed" / "chess_puzzles"

# TASK_INSTRUCTION is the solve prompt published with Epoch AI's Chess Puzzles benchmark,
# VERBATIM (gist fc1c6f9ed32989073f58321b656b7b05, SOLUTION_PROMPT_TEMPLATE); it states the
# answer format.
TASK_INSTRUCTION = """Below is a FEN string representing the state of a chess game. Please analyze the position and determine the best next move for the player whose turn it is. You may think as much as you would like, but please conclude your response with the move expressed as a four-character string stating the starting and ending square of the piece to be moved, using the format "MOVE: b1c3" (without quotes)."""

PROMPT_TEMPLATE_NO_GUIDELINES = TASK_INSTRUCTION + "\n\n{problem}\n\n"

PROMPT_TEMPLATE_WITH_GUIDELINES = (
    TASK_INSTRUCTION
    + "\n\nBefore you begin, here are your past reflections on the most helpful strategies and patterns that could be applied to solve similar tasks:\n{guidelines}"
    + "\n\n{problem}\n\n"
)

# "MOVE: b1c3" (tolerates markdown emphasis, missing space, uppercase squares,
# and an optional trailing promotion piece letter, which can never match a
# 4-char target but must not break extraction of the squares).
_MOVE_TAG_RE = re.compile(r"MOVE\s*:\s*\**\s*([a-h][1-8]\s*[a-h][1-8][qrbn]?)", re.IGNORECASE)
_BARE_MOVE_RE = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", re.IGNORECASE)


class ChessPuzzlesTask(SingleTurnTask):
    """Single-turn best-move chess puzzles (Epoch benchmark set)."""

    task_instruction = TASK_INSTRUCTION
    output_instruction = 'Conclude with "MOVE: <from><to>", e.g. "MOVE: b1c3".'

    def __init__(
        self,
        num_train_items: Optional[int] = None,
        num_eval_items: Optional[int] = None,
        train_file: str = "chess_train.jsonl",
        eval_file: str = "chess_test.jsonl",
    ):
        self.num_train_items = None if num_train_items is None else int(num_train_items)
        self.num_eval_items = None if num_eval_items is None else int(num_eval_items)
        if self.num_train_items is not None and self.num_train_items < 0:
            raise ValueError("chess-puzzles num_train_items must be >= 0.")
        if self.num_eval_items is not None and self.num_eval_items < 0:
            raise ValueError("chess-puzzles num_eval_items must be >= 0.")
        self.train_data_path = CHESS_DATA_ROOT / "training" / train_file
        self.eval_data_path = CHESS_DATA_ROOT / "evaluation" / eval_file
        super().__init__()

    @property
    def name(self) -> str:
        return "chess_puzzles"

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
        """Move extraction: the LAST
        'MOVE: xxxx' tag wins; fallback = the last bare square-pair token."""
        tagged = _MOVE_TAG_RE.findall(full_text)
        if tagged:
            return re.sub(r"\s+", "", tagged[-1]).lower()
        bare = _BARE_MOVE_RE.findall(full_text)
        if bare:
            return bare[-1].lower()
        return ""

    # Stateless string comparison — safe for pooled grading.
    supports_parallel_grading = True

    def evaluate(self, pred: str, all_valid_outputs: List[str]) -> bool:
        if not all_valid_outputs:
            return False
        pred_norm = re.sub(r"\s+", "", (pred or "")).lower()
        if not pred_norm:
            return False
        return any(pred_norm == str(v).strip().lower() for v in all_valid_outputs)

    def _load_rows(self, path: str) -> List[Dict]:
        with open(path, "r") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _build_task_items(self, rows: List[Dict], split: str) -> List[TaskItem]:
        items: List[TaskItem] = []
        for idx, ex in enumerate(rows):
            source_id = str(ex.get("id") or f"{split}_{idx}").strip()
            metadata = {
                "source_id": source_id,
                "dataset": "epoch100",
                "split": split,
            }
            if ex.get("type"):
                metadata["type"] = str(ex["type"]).strip()
            if ex.get("side_to_move"):
                metadata["side_to_move"] = str(ex["side_to_move"]).strip()
            items.append(
                TaskItem(
                    task_item_id=f"chess_puzzles:epoch100:{split}:{source_id}",
                    problem=ex["problem"],
                    all_valid_outputs=ex.get("all_valid_outputs", []),
                    metadata=metadata,
                )
            )
        return items

    def _truncate(self, items: List[TaskItem], limit: Optional[int], split: str) -> List[TaskItem]:
        if limit is None:
            return items
        if len(items) < limit:
            print(
                f"Warning: chess-puzzles {split} split only has {len(items)} items; "
                f"requested {limit}."
            )
        return items[: min(limit, len(items))]

    def load_train_data(self) -> List[TaskItem]:
        items = self._build_task_items(self._load_rows(str(self.train_data_path)), split="train")
        return self._truncate(items, self.num_train_items, "train")

    def load_eval_data(self) -> List[TaskItem]:
        items = self._build_task_items(self._load_rows(str(self.eval_data_path)), split="eval")
        items = self._truncate(items, self.num_eval_items, "eval")
        # Leakage guard: no eval FEN may appear in the train pool.
        train_problems = {row["problem"] for row in self._load_rows(str(self.train_data_path))}
        leaked = [it.problem for it in items if it.problem in train_problems]
        if leaked:
            raise ValueError(
                f"chess-puzzles train/eval leakage: {len(leaked)} eval FENs are in "
                f"the train pool {self.train_data_path.name}, e.g. {leaked[:3]!r}"
            )
        return items
