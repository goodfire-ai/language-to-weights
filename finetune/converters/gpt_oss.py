"""gpt-oss (Harmony) messages converter: token ids + loss mask for one training row.

The converter renders Harmony and supervises the model's complete emission:

    <|channel|>analysis<|message|>{thinking}<|end|>
    <|start|>assistant<|channel|>final<|message|>{content}<|return|>

i.e. mask = 0 over the prompt (including the trailing ``<|start|>assistant`` of the
generation prompt), 1 over everything after it through ``<|return|>``. Thinking and content
pass through byte-exact.

Every record is byte-verified at conversion time against the constant-joined reconstruction: a
record that cannot be reproduced exactly raises instead of training on an approximation.

``convert_messages(messages, tokenizer) -> {"input_ids": [...], "loss_mask": [...]}``.
"""

from __future__ import annotations

import operator
from typing import Any

_ANALYSIS_OPEN = "<|channel|>analysis<|message|>"
_FINAL_BRIDGE = "<|end|><|start|>assistant<|channel|>final<|message|>"
_RETURN = "<|return|>"
_REASONING_EFFORT = "high"  # the effort the model is served with (model card: low/medium/high)


def _ids(encoded: Any) -> list[int]:
    """One flat list of token ids from a tokenizer result (a list, an array or a
    dict-like encoding)."""
    if hasattr(encoded, "keys"):
        if "input_ids" not in encoded:
            raise ValueError("the tokenizer result has no input_ids")
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    try:
        return [operator.index(token) for token in encoded]
    except TypeError as err:
        raise ValueError("expected one sequence of token ids from the tokenizer") from err


def convert_messages(messages: list[dict], tokenizer: Any) -> dict[str, list[int]]:
    """Token IDs + loss mask for a Harmony conversation ending in an
    assistant turn that carries BOTH ``thinking`` and ``content``."""
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("gpt-oss messages must end with an assistant turn")
    last = messages[-1]
    thinking = last.get("thinking")
    content = last.get("content")
    if not thinking or not content:
        raise ValueError(
            "targets require BOTH thinking and content on the "
            "assistant turn (finish_reason=stop harvest gate upstream)"
        )

    # string-level render: byte-fidelity gate
    # Reasoning effort in the rendered system block must match serving (high).
    _kw = {"reasoning_effort": _REASONING_EFFORT}
    gen_str = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, **_kw
    )
    full_str = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, **_kw
    )
    if not full_str.startswith(gen_str):
        raise ValueError("gpt-oss template is not prefix-preserving (string level)")
    completion = full_str[len(gen_str) :]
    expected = f"{_ANALYSIS_OPEN}{thinking}{_FINAL_BRIDGE}{content}{_RETURN}"
    if completion != expected:
        raise ValueError(
            "Harmony reconstruction mismatch: rendered completion is not the "
            "constant-joined channels (template drift or field mutation); "
            f"lens {len(completion)} vs {len(expected)}"
        )

    # token-level render: the actual training tensors
    given = _ids(
        tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True, **_kw
        )
    )
    whole = _ids(
        tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, **_kw)
    )
    if whole[: len(given)] != given:
        raise ValueError("gpt-oss template is not prefix-preserving (token level)")
    supervised = len(whole) - len(given)
    if supervised <= 0:
        raise ValueError("no supervised assistant tokens")

    ret_id = tokenizer.convert_tokens_to_ids(_RETURN)
    if ret_id is None or whole[-1] != ret_id:
        raise ValueError(f"assistant turn must end with {_RETURN!r} (got id {whole[-1]})")

    return {"input_ids": whole, "loss_mask": [0] * len(given) + [1] * supervised}
