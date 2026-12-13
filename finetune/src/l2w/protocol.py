"""Read the shared protocol (configs/protocol.json) and derive per-model settings and
output budgets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _nonnegative_int(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def load_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_text())
    if protocol["environment"]["version"] != "0.3.1":
        raise ValueError("environment.version must be 0.3.1")
    core = protocol["core"]
    if core["knn_z"] != "num_train_items" or (
        core["train_top_k_lessons"],
        core["evaluation_top_k_lessons"],
    ) != (25, 25):
        raise ValueError("core: knn_z must be num_train_items and both top-k values 25")
    if protocol["execution"]["sft"] != "local":
        raise ValueError("execution.sft must be 'local'")
    expected_models = {
        "oss120b": ("openai/gpt-oss-120b", 32768),
        "qwen27b": ("Qwen/Qwen3.8-27B", 65536),
    }
    for name, (model_id, window) in expected_models.items():
        settings = protocol["models"][name]
        if (settings["model_id"], settings["context_window_tokens"]) != (model_id, window):
            raise ValueError(f"{name}: expected {model_id} with a {window}-token context window")
    return protocol


def protocol_digest(protocol: dict) -> str:
    payload = json.dumps(protocol, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def model_settings(protocol: dict, model: str) -> dict:
    """Explicit sampling and context values for one model."""
    return {**protocol["generation"], **protocol["models"][model]}


def completion_budget(
    protocol: dict,
    model: str,
    rendered_prompt_tokens: int,
    *,
    paired_prompt_tokens: tuple[int, ...] = (),
) -> int:
    """Bound output by the complete rendered input; never truncate that input.

    For a paired comparison, supply the other arms' prompt lengths to every
    call so all arms receive the same output allowance.
    """
    lengths = (rendered_prompt_tokens, *paired_prompt_tokens)
    for value in lengths:
        _nonnegative_int(value, "rendered_prompt_tokens")
    settings = model_settings(protocol, model)
    window = settings["context_window_tokens"]
    cap = settings["max_completion_tokens"]
    margin = settings["context_safety_margin_tokens"]
    for name, value in [
        ("context_window_tokens", window),
        ("max_completion_tokens", cap),
        ("context_safety_margin_tokens", margin),
    ]:
        _nonnegative_int(value, name)
    available = min(cap, window - max(lengths) - margin)
    if available <= 0:
        raise ValueError(
            "Rendered prompt leaves no completion space; refuse dispatch without truncating it"
        )
    return available
