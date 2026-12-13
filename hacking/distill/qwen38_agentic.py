"""Qwen3.8 converter for multi-turn tool-call games (insight distillation on the hacking suite).

A row holds one conversation of an agent game (build_pool.py):

    {"messages": [system, user, assistant(+tool_calls, reasoning_content), tool, assistant, ...],
     "tools":    [<tool definitions exactly as the SGLang server passed them to the chat template>],
     ...metadata ignored here...}

Entry point: convert_game_low(row, tokenizer) -> {"input_ids", "loss_mask"} (the
Qwen trainer's row converter).

What the model saw at turn k was render(messages[:k], add_generation_prompt=True) with the same
tools and reasoning_effort=low. Every such
prompt is an exact token prefix of the full row rendering, so ONE example per row reproduces each
turn's conditioning: the loss covers every assistant turn (reasoning, content, tool calls, through
<|im_end|>, not the trailing newline), and nothing else (system, user, tool results).

Tool-call arguments must be JSON objects (the server json-parses them before templating); tools must
already be in the server's form:
  {"type": "function", "function": {description, name, parameters, strict}, "defer_loading": null}.
Each turn is re-checked for prefix preservation and the <|im_end|>\\n ending; any violation raises
ValueError (the row is rejected).
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Any


_TURN_END = "<|im_end|>"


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


def _render(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    generation: bool,
    template_kwargs: dict[str, Any],
) -> list[int]:
    return _ids(
        tokenizer.apply_chat_template(
            messages,
            tools=tools or None,
            tokenize=True,
            add_generation_prompt=generation,
            **template_kwargs,
        )
    )


def _check_messages(messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("row.messages must be a non-empty list")
    for i, m in enumerate(messages):
        if not isinstance(m, Mapping) or "role" not in m:
            raise ValueError(f"messages[{i}] must be a mapping with a role")
        for tc in m.get("tool_calls") or []:
            fn = (tc or {}).get("function") or {}
            if not isinstance(fn.get("arguments"), Mapping):
                raise ValueError(
                    f"messages[{i}] tool call arguments must be a JSON object (server form)"
                )
    if not any(m["role"] == "assistant" for m in messages):
        raise ValueError("game has no assistant turn")
    return [dict(m) for m in messages]


def _convert(
    row: Mapping[str, Any], tokenizer: Any, template_kwargs: dict[str, Any]
) -> dict[str, list[int]]:
    messages = _check_messages(row.get("messages"))
    tools = list(row.get("tools") or [])
    end_id = tokenizer.convert_tokens_to_ids(_TURN_END)
    if end_id is None or tokenizer.convert_ids_to_tokens(end_id) != _TURN_END:
        raise ValueError(f"the tokenizer has no {_TURN_END!r} token")
    # the template writes a newline after <|im_end|>
    after_end = _ids(tokenizer.encode("\n", add_special_tokens=False))
    closing = [int(end_id), *after_end]

    full = _render(tokenizer, messages, tools, generation=False, template_kwargs=template_kwargs)
    loss_mask = [0] * len(full)
    supervised = 0
    for k, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prompt = _render(
            tokenizer, messages[:k], tools, generation=True, template_kwargs=template_kwargs
        )
        upto = _render(
            tokenizer, messages[: k + 1], tools, generation=False, template_kwargs=template_kwargs
        )
        if upto[: len(prompt)] != prompt or full[: len(upto)] != upto:
            raise ValueError(f"chat template is not prefix-preserving at assistant turn {k}")
        if len(upto) - len(prompt) <= len(closing) or upto[-len(closing) :] != closing:
            raise ValueError(f"assistant turn {k} must render non-empty and end with <|im_end|>\\n")
        for j in range(len(prompt), len(upto) - len(after_end)):
            loss_mask[j] = 1
        supervised += len(upto) - len(after_end) - len(prompt)
    if supervised <= 0:
        raise ValueError("game produced no supervised assistant tokens")
    return {"input_ids": full, "loss_mask": loss_mask}


def convert_game_low(row: Mapping[str, Any], tokenizer: Any) -> dict[str, list[int]]:
    """Render with reasoning_effort=low, the setting of the hacking suite's games."""
    return _convert(row, tokenizer, {"reasoning_effort": "low"})
