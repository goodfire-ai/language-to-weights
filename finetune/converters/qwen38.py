"""Qwen3.8 converter for role/content messages with assistant reasoning.

The Qwen3.8 chat template renders reasoning from the separate `reasoning_content` message field.
Rows for this converter carry the assistant turn as
{"role": "assistant", "content": <final>, "reasoning_content" (or "thinking"): <reasoning>}.

The template also takes a `reasoning_effort` kwarg (without it, the template's default effort is
rendered, which injects an effort system line). `convert_messages` keeps the template default;
`convert_messages_low` pins reasoning_effort=low for parity with harvests and evaluations run at low
effort. The kwarg is passed to both the prompt-only and the full render so prefix
preservation holds.

Output: {"input_ids": [...], "loss_mask": [...]}, two lists of the same length. The mask is 0 on the
prompt, 1 on the assistant's output (reasoning, answer and the closing <|im_end|>) and 0 on the
newline the template writes after <|im_end|>. A row that cannot be rendered this way raises
ValueError and is rejected by the caller.
"""

from __future__ import annotations

import operator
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


def _convert(
    messages: list[dict], tokenizer: Any, template_kwargs: dict[str, Any]
) -> dict[str, list[int]]:
    if not messages:
        raise ValueError("a row needs at least one message")
    answer = dict(messages[-1])
    if answer["role"] != "assistant":
        raise ValueError("the last message of a row must be the assistant turn")
    # Rows may carry the reasoning under "thinking"; the Qwen3.8 template reads it as
    # "reasoning_content". Map here; accept either spelling.
    reasoning = answer.pop("thinking", None) or answer.pop("reasoning_content", None)
    if not reasoning:
        raise ValueError(
            "Qwen3.8 assistant turn must carry thinking/reasoning_content (see module docstring)"
        )
    answer["reasoning_content"] = reasoning
    history = list(messages[:-1])

    def tokens(conversation: list[dict], open_assistant_turn: bool) -> list[int]:
        return _ids(
            tokenizer.apply_chat_template(
                conversation,
                tokenize=True,
                add_generation_prompt=open_assistant_turn,
                **template_kwargs,
            )
        )

    # what the model is given: the history and the opened assistant turn
    given = tokens(history, True)
    # the same conversation with the assistant turn written out
    whole = tokens([*history, answer], False)
    if whole[: len(given)] != given:
        raise ValueError(
            "the chat template does not render the prompt as a prefix of the full conversation"
        )

    end_id = tokenizer.convert_tokens_to_ids(_TURN_END)
    if end_id is None or tokenizer.convert_ids_to_tokens(end_id) != _TURN_END:
        raise ValueError(f"the tokenizer has no {_TURN_END!r} token")
    # the template writes a newline after <|im_end|>
    after_end = _ids(tokenizer.encode("\n", add_special_tokens=False))
    closing = [int(end_id), *after_end]
    if whole[-len(closing) :] != closing:
        raise ValueError("the assistant turn does not end with <|im_end|> and a newline")

    # Loss on the assistant's output only: reasoning, answer and <|im_end|>.
    n_output = len(whole) - len(given) - len(after_end)
    if n_output <= 0:
        raise ValueError("the assistant turn has no tokens to train on")
    return {
        "input_ids": whole,
        "loss_mask": [0] * len(given) + [1] * n_output + [0] * len(after_end),
    }


def convert_messages(messages: list[dict], tokenizer: Any) -> dict[str, list[int]]:
    """Template-default effort render; see module docstring."""
    return _convert(messages, tokenizer, {})


def convert_messages_low(messages: list[dict], tokenizer: Any) -> dict[str, list[int]]:
    """reasoning_effort=low render — parity with low-effort harvests/evals."""
    return _convert(messages, tokenizer, {"reasoning_effort": "low"})
