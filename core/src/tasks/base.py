# src/tasks/base.py
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import json


@dataclass
class TaskItem:
    task_item_id: str
    problem: str
    all_valid_outputs: Any
    metadata: Dict[str, Any] = field(default_factory=dict)


class SingleTurnTask(ABC):
    """
    One prompt -> one answer -> scored.
    """

    # Subclasses should override these with their module-level constants.
    # TASK_INSTRUCTION: describes the task (everything before the problem).
    # OUTPUT_INSTRUCTION: tells the model what format to answer in.
    task_instruction: str = ""
    output_instruction: str = ""

    def __init__(self):
        self.train_data = self.load_train_data()
        self.eval_data = self.load_eval_data()

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Return the name of the task.
        """
        raise NotImplementedError

    @abstractmethod
    def build_solve_prompt(self, problem: str, guidelines: Optional[str]) -> str:
        """
        Construct the full solve-time prompt given the problem and optional retrieved guidelines.
        """
        raise NotImplementedError

    @abstractmethod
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
        """
        Construct the full contrast-time prompt given the wrong and right prompts and traces.
        The runner requests lessons labelled "specific" or "meta".
        """
        raise NotImplementedError

    @staticmethod
    def _format_reflection_template(
        template: str,
        *,
        num_lessons: int = 3,
        max_words: int = 30,
        **kwargs,
    ) -> str:
        return template.format(
            num_lessons=max(1, int(num_lessons)),
            max_words=max(1, int(max_words)),
            **kwargs,
        )

    @abstractmethod
    def parse_answer(self, full_text: str) -> str:
        """
        Extract the *final* model answer from the raw model output (which may include
        chain-of-thought). Should return a normalized string suitable for evaluation.
        """
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, pred: str, all_valid_outputs: Any) -> bool:
        """
        Return True if `pred` is correct given the task-specific target payload.
        """
        raise NotImplementedError

    def score_prediction(self, pred: str, target: Any) -> float:
        """
        Return a numeric verifier score for `pred`.
        Default single-turn tasks are binary scored.
        """
        return 1.0 if self.evaluate(pred, target) else 0.0

    def uses_verifier_score_for_reward(self) -> bool:
        """
        Return True when reward/advantage updates should use score_prediction()
        rather than binary correctness.
        """
        return False

    @abstractmethod
    def load_train_data(self) -> List[TaskItem]:
        """
        Load data from a given file path (e.g., JSONL file).
        Must be implemented by each specific task.
        """
        raise NotImplementedError

    @abstractmethod
    def load_eval_data(self) -> List[TaskItem]:
        """
        Load data from a given file path (e.g., JSONL file).
        Must be implemented by each specific task.
        """
        raise NotImplementedError

    def format_reference_answer_for_prompt(self, all_valid_outputs: Any) -> Optional[str]:
        """
        Best-effort formatting of the task's reference answer(s) for prompt-time use.
        """

        def _stringify(value: Any) -> Optional[str]:
            if value is None:
                return None
            if isinstance(value, str):
                text = value.strip()
                return text or None
            if isinstance(value, (int, float, bool)):
                return str(value)
            try:
                rendered = json.dumps(value, ensure_ascii=False, default=str)
            except Exception:
                rendered = str(value)
            rendered = rendered.strip()
            return rendered or None

        if all_valid_outputs is None:
            return None
        if isinstance(all_valid_outputs, (list, tuple)):
            if not all_valid_outputs:
                return None
            if len(all_valid_outputs) == 1:
                return _stringify(all_valid_outputs[0])
            rendered = _stringify(list(all_valid_outputs))
            if rendered is None:
                return None
            return "Any one of the following answers is correct:\n" + rendered
        return _stringify(all_valid_outputs)

    def build_dataset_summary(
        self,
        *,
        full_train_items: Optional[List[TaskItem]] = None,
        train_items: Optional[List[TaskItem]] = None,
        dev_items: Optional[List[TaskItem]] = None,
        eval_items: Optional[List[TaskItem]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Optionally return task-specific metadata about the realized dataset split.
        Default tasks do not expose any extra summary.
        """
        return None
