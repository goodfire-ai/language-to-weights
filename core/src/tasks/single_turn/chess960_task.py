from typing import List, Dict, Optional
from pathlib import Path

from .chess_puzzles_task import ChessPuzzlesTask
from ..base import TaskItem

# Chess960 puzzles: FEN in, unique best move out, with the prompt and the MOVE: grading of
# ChessPuzzlesTask. The subclass sets the data location and the provenance tags. Every
# position is castling-free, so the FENs are ordinary chess positions and the prompt does not
# mention Chess960.

CHESS960_DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "processed" / "chess960"


class Chess960Task(ChessPuzzlesTask):
    """Single-turn best-move puzzles mined from post-cutoff Chess960 games."""

    def __init__(
        self,
        num_train_items: Optional[int] = None,
        num_eval_items: Optional[int] = None,
        train_file: Optional[str] = None,
        eval_file: Optional[str] = None,
    ):
        # The base __init__ loads data immediately, so paths must be set
        # BEFORE it runs — skip ChessPuzzlesTask.__init__ (which resolves
        # under the Epoch data root) and call the base directly.
        self.num_train_items = None if num_train_items is None else int(num_train_items)
        self.num_eval_items = None if num_eval_items is None else int(num_eval_items)
        if self.num_train_items is not None and self.num_train_items < 0:
            raise ValueError("chess960 num_train_items must be >= 0.")
        if self.num_eval_items is not None and self.num_eval_items < 0:
            raise ValueError("chess960 num_eval_items must be >= 0.")

        def _resolve(name: str, subdir: str) -> Path:
            p = Path(name)
            return p if p.is_absolute() else CHESS960_DATA_ROOT / subdir / name

        self.train_data_path = _resolve(train_file or "chess960_train.jsonl", "training")
        self.eval_data_path = _resolve(eval_file or "chess960_test.jsonl", "evaluation")
        super(ChessPuzzlesTask, self).__init__()

    @property
    def name(self) -> str:
        return "chess960"

    def _build_task_items(self, rows: List[Dict], split: str) -> List[TaskItem]:
        items: List[TaskItem] = []
        for idx, ex in enumerate(rows):
            source_id = str(ex.get("id") or f"{split}_{idx}").strip()
            metadata = {
                "source_id": source_id,
                "dataset": "chess960_mined",
                "split": split,
            }
            for key in ("type", "side_to_move", "game_id", "month"):
                if ex.get(key):
                    metadata[key] = str(ex[key]).strip()
            items.append(
                TaskItem(
                    task_item_id=f"chess960:mined:{split}:{source_id}",
                    problem=ex["problem"],
                    all_valid_outputs=ex.get("all_valid_outputs", []),
                    metadata=metadata,
                )
            )
        return items
