"""Frozen task splits and one score path, through the pinned verifiers Taskset.

Reuses the CoreSTVfTask wrapper and the CORE task graders (core_singleturn),
rather than copying a grader into each script. No model requests are made here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from verifiers.v1.trace import MessageNode, TraceTask

from core_singleturn.taskset import CoreSTData, CoreSTVfTask


def load_frozen_rows(dataset_dir: Path, manifest_path: Path, task: str, split: str) -> list[dict]:
    """Check both splits before returning either: bytes, IDs, labels, prompts."""
    manifest = json.loads(manifest_path.read_text())
    # tasks are whatever data/manifest.json freezes
    if task not in manifest["tasks"] or split not in ("train", "dev"):
        raise ValueError("Unknown task or split")
    all_rows: dict[str, list[dict]] = {}
    for name in ("train", "dev"):
        spec = manifest["tasks"][task][name]
        path = dataset_dir / spec["file"]
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != spec["sha256"]:
            raise ValueError(f"Frozen file hash mismatch: {path}")
        rows = []
        for line in payload.decode().splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            label = json.loads(raw["label"]) if isinstance(raw["label"], str) else raw["label"]
            if label["task"] != task:
                raise ValueError(f"Wrong task label in {path}")
            if not isinstance(raw["prompt"], str) or not raw["prompt"].strip():
                raise ValueError(f"Missing prompt in {path}")
            rows.append(
                {
                    "prompt": raw["prompt"],
                    "task_item_id": str(label["task_item_id"]),
                    "valid_outputs": label["all_valid_outputs"],
                    # optional per-item system message and split family
                    "system": label.get("system"),
                    "family": label.get("family"),
                }
            )
        ids = [r["task_item_id"] for r in rows]
        if len(rows) != spec["count"] or len(set(ids)) != len(ids) or ids != spec["ids"]:
            raise ValueError(f"Frozen item identity mismatch: {path}")
        # explicit train-item exclusions recorded in the manifest (crosspl train:335, whose prompt
        # is byte-identical to an eval item): applied AFTER the file identity check, BEFORE the
        # leakage checks. Eval split is never touched.
        excluded = (
            set(manifest["tasks"][task].get("excluded_train_ids", [])) if name == "train" else set()
        )
        if excluded:
            if not excluded <= set(ids):
                raise ValueError(
                    f"excluded_train_ids not in the frozen train file: {sorted(excluded - set(ids))}"
                )
            rows = [r for r in rows if r["task_item_id"] not in excluded]
        all_rows[name] = rows
    if {r["task_item_id"] for r in all_rows["train"]} & {
        r["task_item_id"] for r in all_rows["dev"]
    }:
        raise ValueError("Train/development ID overlap")
    if {r["prompt"].strip() for r in all_rows["train"]} & {
        r["prompt"].strip() for r in all_rows["dev"]
    }:
        raise ValueError("Train/development exact-prompt overlap")
    return all_rows[split]


class FrozenTasksetConfig(vf.TasksetConfig):
    # a key of data/manifest.json "tasks" AND of core_singleturn.grading.REGISTRY (validated in
    # load_frozen_rows / grade)
    task_name: str
    split: Literal["train", "dev"]
    dataset_dir: Path
    manifest_path: Path


class FrozenTaskset(vf.Taskset[CoreSTVfTask, FrozenTasksetConfig]):
    def load(self) -> list[CoreSTVfTask]:
        if version("verifiers") != "0.3.1":
            raise RuntimeError("Only verifiers==0.3.1 has been validated for this protocol")
        rows = load_frozen_rows(
            self.config.dataset_dir,
            self.config.manifest_path,
            self.config.task_name,
            self.config.split,
        )
        return [
            CoreSTVfTask(
                CoreSTData(
                    idx=i,
                    prompt=row["prompt"],
                    core_task=self.config.task_name,
                    task_item_id=row["task_item_id"],
                    valid_outputs=row["valid_outputs"],
                ),
                self.config.task,
            )
            for i, row in enumerate(rows)
        ]


@dataclass(frozen=True)
class ScoredCompletion:
    task_item_id: str
    reasoning: str
    final: str
    scored_model_solution: str
    prediction: str
    reward: float
    is_correct: bool


async def score_completion(task: CoreSTVfTask, *, reasoning: str, final: str) -> ScoredCompletion:
    """One adapter boundary for CORE solves, harvests and evaluation.

    For renderers whose response is one inline reasoning/final string, pass that
    string as final and reasoning=''. Preserve the original channels in artifacts.
    Lessons belong to solver input; they are never concatenated into grading text.
    """
    # the graded surface honours the task's grade_on_final_text: final channel for CrossPL,
    # reasoning+final otherwise
    from core_singleturn.grading import grade_surface

    full_text = grade_surface(task.data.core_task, reasoning, final)
    trace = vf.Trace(
        task=TraceTask(type="CoreSTVfTask", data=task.data),
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        nodes=[MessageNode(message=vf.AssistantMessage(content=full_text), sampled=True)],
    )
    await task.score(trace)
    reward = trace.rewards["correct"]
    if reward is None:
        raise RuntimeError("Verifier returned no reward")
    return ScoredCompletion(
        task.data.task_item_id,
        reasoning,
        final,
        full_text,
        str(trace.info["prediction"]),
        float(reward.score),
        bool(trace.info["is_correct"]),
    )
