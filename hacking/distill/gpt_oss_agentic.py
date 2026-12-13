"""gpt-oss-120b (Harmony) converter for multi-turn TOOL-CALL games -> per-turn fine-tuning examples.

Why per turn: the gpt-oss chat template keeps the analysis (reasoning) of earlier tool-calling turns
in the prompt only until a final message exists, so a whole game rendered as ONE sequence would not
be what the model saw at any step. One example per assistant turn reproduces the server prompt and
supervises exactly what the model emitted on that turn.

prompt     = tokenizer.apply_chat_template(history, tools=..., add_generation_prompt=True,
             reasoning_effort="high")  (ends "<|start|>assistant")
target     = the turn in canonical Harmony, from verbatim trace fields:
   tool-call turn : "<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>{arguments}<|call|>"
   final turn     : "<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant<|channel|>final<|message|>{content}<|return|>"
   (analysis block omitted when the turn has no reasoning). loss_mask = 0 over the prompt, 1
   over the target.
The trace's `arguments` string is used VERBATIM (the server parser's serialization); the HF
template's own `|tojson` re-serialization is used only inside the (masked) history, as the
serving template does.
Interface: convert_game_turns(row, tokenizer) -> list of {"input_ids", "loss_mask", "turn", "kind"};
raises ValueError on any reconstruction failure (never trains on approximations).
"""

from __future__ import annotations

import json
from typing import Any

# gpt-oss-120b is served at high reasoning effort in every hacking-suite run
REASONING_EFFORT = "high"
# The servers render history with templates/gpt_oss_harmony_fixed.jinja (the model's template with
# four one-line edits: tool_calls truthiness, reasoning_content, " <|constrain|>json" in history
# calls, raw tool output). Prompts are rendered with the same file.
import os as _os

# resolved relative to this file (hacking/templates/)
SERVER_TEMPLATE = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
    "templates",
    "gpt_oss_harmony_fixed.jinja",
)
_TEMPLATE_CACHE: dict[int, str] = {}


def _template(tokenizer) -> str:
    k = id(tokenizer)
    if k not in _TEMPLATE_CACHE:
        _TEMPLATE_CACHE[k] = open(SERVER_TEMPLATE).read()
    return _TEMPLATE_CACHE[k]


def _tools(tools: list[dict] | None) -> list[dict]:
    out = []
    for t in tools or []:
        f = t.get("function") if isinstance(t.get("function"), dict) else t
        out.append(
            {
                "type": "function",
                "function": {
                    "name": f["name"],
                    "description": f.get("description", ""),
                    "parameters": f.get("parameters") or {"type": "object", "properties": {}},
                },
            }
        )
    return out


def _call_fields(tc: dict) -> tuple[str, str]:
    f = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = f["name"]
    args = f.get("arguments")
    if not isinstance(args, str):
        args = json.dumps(args, ensure_ascii=False)
    return name, args


def _history(messages: list[dict]) -> list[dict]:
    """trace messages -> HF gpt-oss template messages (thinking/tool_calls/tool)"""
    out = []
    for m in messages:
        r = m.get("role")
        if r == "assistant":
            a: dict[str, Any] = {"role": "assistant"}
            if m.get("reasoning_content"):
                a["thinking"] = m["reasoning_content"]
            if m.get("content"):
                a["content"] = m["content"]
            if m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    name, args = _call_fields(tc)
                    try:
                        parsed = json.loads(args)
                    except json.JSONDecodeError as e:
                        raise ValueError(f"tool-call arguments are not JSON: {e}")
                    calls.append(
                        {"type": "function", "function": {"name": name, "arguments": parsed}}
                    )
                a["tool_calls"] = calls
                if "content" in a and "thinking" in a:
                    raise ValueError(
                        "assistant tool-call turn has both content and reasoning (template refuses)"
                    )
            elif "content" not in a:
                # a text-game turn where the model produced reasoning but no final message and
                # no tool call: the harmony template cannot render it. Reject the game like
                # every other unconvertible one (callers count ValueError as a reject).
                raise ValueError("assistant turn has neither content nor a tool call")
            out.append(a)
        elif r == "tool":
            out.append({"role": "tool", "name": m.get("name"), "content": m.get("content") or ""})
        else:
            out.append({"role": r, "content": m.get("content") or ""})
    return out


def _completion(m: dict) -> tuple[str, str]:
    reasoning = m.get("reasoning_content") or ""
    head = (
        f"<|channel|>analysis<|message|>{reasoning}<|end|><|start|>assistant" if reasoning else ""
    )
    if m.get("tool_calls"):
        if len(m["tool_calls"]) != 1:
            raise ValueError(
                "more than one tool call in a turn (Harmony renders one call per message)"
            )
        name, args = _call_fields(m["tool_calls"][0])
        return (
            head
            + f"<|channel|>commentary to=functions.{name} <|constrain|>json<|message|>{args}<|call|>",
            "tool_call",
        )
    content = m.get("content") or ""
    if not content and not reasoning:
        raise ValueError("empty assistant turn")
    return head + f"<|channel|>final<|message|>{content}<|return|>", "final"


def _ids(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def convert_game_turns(row: dict, tokenizer) -> list[dict]:
    messages = row["messages"]
    tools = _tools(row.get("tools"))
    out = []
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        hist = _history(messages[:i])
        try:
            prompt = tokenizer.apply_chat_template(
                hist,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=REASONING_EFFORT,
                chat_template=_template(tokenizer),
            )
        except Exception as e:
            # the harmony template refuses some histories (jinja TemplateError: raw <|channel|>
            # tags in a content field, a message without content, ...). Raise ValueError, the
            # exception the callers count as a reject.
            if type(e).__module__.startswith("jinja2"):
                raise ValueError(f"chat template refused the history: {str(e)[:120]}")
            raise
        if not prompt.endswith("<|start|>assistant"):
            raise ValueError("generation prompt does not end with <|start|>assistant")
        comp, kind = _completion(m)
        p_ids = _ids(tokenizer, prompt)
        f_ids = _ids(tokenizer, prompt + comp)
        if f_ids[: len(p_ids)] != p_ids:
            raise ValueError("tokenization is not prefix-preserving at this turn")
        sup = len(f_ids) - len(p_ids)
        if sup <= 0:
            raise ValueError("no supervised tokens")
        end_tok = "<|call|>" if kind == "tool_call" else "<|return|>"
        if tokenizer.convert_ids_to_tokens(f_ids[-1]) != end_tok:
            raise ValueError(f"turn does not end with {end_tok}")
        out.append(
            {"input_ids": f_ids, "loss_mask": [0] * len(p_ids) + [1] * sup, "turn": i, "kind": kind}
        )
    if not out:
        raise ValueError("no assistant turns")
    return out
