"""Prompt rendering and output-budget planning for the Tinker scripts.

Loads the frozen splits, renders every prompt with the model's renderer and derives the output
allowance from the protocol's context rule over the actual rendered prompts.
Insight-conditioned prompts use the task's own template, byte-identical to the CORE runner.
Nothing here contacts Tinker.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Sequence

from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from l2w.environments import FrozenTaskset, FrozenTasksetConfig
from l2w.protocol import completion_budget, load_protocol, model_settings

PROJECT = Path(__file__).resolve().parents[2]
# frozen split files (export_frozen_splits.py)
DEFAULT_DATA_DIR = Path(os.environ.get("L2W_FROZEN_DATA_DIR", str(PROJECT / "data/frozen")))
DEFAULT_MANIFEST = PROJECT / "data/manifest.json"
DEFAULT_PROTOCOL = PROJECT / "configs/protocol.json"
LESSON_HEADER = (
    "Before you begin, here are your past reflections on the most helpful strategies and "
    "patterns that could be applied to solve similar tasks:"
)


def format_lesson_block(lesson_texts: Sequence[str]) -> str:
    """The CORE runner's _format_lesson_context_from_dicts: a plain numbered list."""
    return "\n".join(f"{i + 1}. {t}" for i, t in enumerate(lesson_texts))


def guided_prompt(task: str, bare_prompt: str, lesson_block: str) -> str:
    """Render the lesson-conditioned prompt exactly as the CORE runner's task templates do."""
    if task == "mathgap":
        # mathgap_task.py: NO_GUIDELINES = "{problem}"; WITH_GUIDELINES = header + guidelines +
        # "\n\nNow here is the task:\n{problem}"
        return f"{LESSON_HEADER}\n{lesson_block}\n\nNow here is the task:\n{bare_prompt}"
    if task == "matchstick":
        marker = "\n\nNow here is the new equation that you have to correct, following the rules described above:\n"
        if bare_prompt.count(marker) != 1:
            raise ValueError("matchstick bare prompt does not match the task template")
        instruction, rest = bare_prompt.split(marker)
        return f"{instruction}\n\n{LESSON_HEADER}\n{lesson_block}{marker}{rest}"
    # countdown and chess960: both templates put the lesson header right after TASK_INSTRUCTION,
    # like matchstick
    if task == "countdown":
        # countdown_task.py: NO = INSTRUCTION + marker + problem + "\n\n" + OUTPUT + "\n"; WITH =
        # INSTRUCTION + "\n\n" + header + guidelines + marker + ...
        marker = "\n\nNow here is the new puzzle that you have to solve, following the rules described above:\n"
        if bare_prompt.count(marker) != 1:
            raise ValueError("countdown bare prompt does not match the task template")
        instruction, rest = bare_prompt.split(marker)
        return f"{instruction}\n\n{LESSON_HEADER}\n{lesson_block}{marker}{rest}"
    if task == "chess960":
        # chess_puzzles_task.py (Chess960 inherits the prompt verbatim): NO = INSTRUCTION + "\n\n" +
        # problem + "\n\n"; WITH = INSTRUCTION + "\n\n" + header + "\n" + guidelines + "\n\n" +
        # problem + "\n\n". The instruction has no marker after it, so split on the runner's own
        # TASK_INSTRUCTION constant.
        try:
            from tasks.single_turn.chess_puzzles_task import TASK_INSTRUCTION as CHESS_INSTRUCTION
        except ImportError:
            sys.path.insert(
                0, os.path.join(os.environ.get("L2W_CORE_DIR", str(PROJECT.parent / "core")), "src")
            )
            from tasks.single_turn.chess_puzzles_task import TASK_INSTRUCTION as CHESS_INSTRUCTION
        prefix = CHESS_INSTRUCTION + "\n\n"
        if not bare_prompt.startswith(prefix):
            raise ValueError("chess960 bare prompt does not start with the task instruction")
        return f"{prefix}{LESSON_HEADER}\n{lesson_block}\n\n{bare_prompt[len(prefix) :]}"
    if task == "enigmata_big_bench_symbolic":
        # enigmata_task.py: bare = the vendored dataset prompt VERBATIM; guided = _GUIDELINES_PREFIX
        # (header + "\n" + guidelines + "\n\n") + problem
        return f"{LESSON_HEADER}\n{lesson_block}\n\n{bare_prompt}"
    if task == "crosspl":
        # crosspl_task.py: bare = the self-contained instruction VERBATIM; guided =
        # GUIDELINES_PREAMBLE.format(guidelines=block) + problem. Import the runner's constant so
        # the bytes cannot drift.
        try:
            from tasks.single_turn.crosspl_task import GUIDELINES_PREAMBLE
        except ImportError:
            sys.path.insert(
                0, os.path.join(os.environ.get("L2W_CORE_DIR", str(PROJECT.parent / "core")), "src")
            )
            from tasks.single_turn.crosspl_task import GUIDELINES_PREAMBLE
        return GUIDELINES_PREAMBLE.format(guidelines=lesson_block) + bare_prompt
    if task == "mathconstruct":
        # mathconstruct_task.py: PROMPT_TEMPLATE_NO_GUIDELINES = "{problem}";
        # PROMPT_TEMPLATE_WITH_GUIDELINES = header + "\n" + guidelines + "\n\n" + problem (same
        # shape as enigmata).
        return f"{LESSON_HEADER}\n{lesson_block}\n\n{bare_prompt}"
    raise ValueError(task)


def split_reasoning_final(message: dict) -> tuple[str, str]:
    content = message["content"]
    if isinstance(content, str):
        return "", content
    reasoning = "".join(p["thinking"] for p in content if p.get("type") == "thinking")
    final = "".join(p["text"] for p in content if p.get("type") == "text")
    return reasoning, final


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def resolve_plan(
    *,
    task: str,
    model_key: str,
    protocol_path: Path = DEFAULT_PROTOCOL,
    data_dir: Path = DEFAULT_DATA_DIR,
    manifest_path: Path = DEFAULT_MANIFEST,
    lesson_block: str | None = None,
    renderer_override: str | None = None,
) -> dict:
    """Load tasks, render every train/dev prompt with the model's renderer, and
    derive the allowance.

    Paired-arm rule: the allowance is min(cap, window - LONGEST rendered prompt across train+dev
    of THIS run's prompt variant - margin). A lesson-conditioned run therefore gets one allowance
    for all its prompts; a paired bare comparator must be launched with the same explicit allowance
    so both arms share the effective budget.
    """
    protocol = load_protocol(protocol_path)
    settings = model_settings(protocol, model_key)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    tokenizer = get_tokenizer(settings["model_id"])
    renderer = renderers.get_renderer(
        renderer_override or settings["renderer"], tokenizer=tokenizer
    )
    splits = {}
    max_prompt = 0
    for split in ("train", "dev"):
        tasks = FrozenTaskset(
            FrozenTasksetConfig(
                task_name=task, split=split, dataset_dir=data_dir, manifest_path=manifest_path
            )
        ).load()
        rows = []
        for t in tasks:
            text = (
                guided_prompt(task, t.data.prompt, lesson_block) if lesson_block else t.data.prompt
            )
            n_tok = renderer.build_generation_prompt([{"role": "user", "content": text}]).length
            max_prompt = max(max_prompt, n_tok)
            rows.append(
                {
                    "task": t,
                    "task_item_id": t.data.task_item_id,
                    "prompt_text": text,
                    "prompt_tokens": n_tok,
                }
            )
        splits[split] = rows
    allowance = completion_budget(protocol, model_key, max_prompt)
    audit = {
        "model_key": model_key,
        "model_id": settings["model_id"],
        "renderer": renderer_override or settings["renderer"],
        "prompt_variant": "guided" if lesson_block else "bare",
        "lesson_block_sha256": sha256_text(lesson_block) if lesson_block else None,
        "max_rendered_prompt_tokens": max_prompt,
        "context_window_tokens": settings["context_window_tokens"],
        "max_completion_tokens_cap": settings["max_completion_tokens"],
        "margin": settings["context_safety_margin_tokens"],
        "allowance": allowance,
        "sampling": {
            k: settings[k]
            for k in (
                "temperature",
                "top_p",
                "top_k",
                "reasoning_effort",
                "presence_penalty",
                "repetition_penalty",
                "min_p",
            )
        },
        "prompt_tokens": {
            s: {
                "min": min(r["prompt_tokens"] for r in rows),
                "max": max(r["prompt_tokens"] for r in rows),
                "mean": sum(r["prompt_tokens"] for r in rows) / len(rows),
            }
            for s, rows in splits.items()
        },
    }
    return {
        "protocol": protocol,
        "settings": settings,
        "renderer": renderer,
        "splits": splits,
        "allowance": allowance,
        "audit": audit,
    }
