"""Lenient parser for gpt-oss-120b tool calls that the SGLang server (0.5.14) returns as plain
text.

SGLang's GptOssDetector only accepts
    <|start|>assistant<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>ARGS<|call|>
openai_harmony's own parser accepts a
function call in either channel with any/no content-type, e.g.
    <|start|>assistant<|channel|>analysis to=functions.read_file code<|message|>{"path":"problem.txt"}<|call|>
    <|start|>assistant<|channel|>commentary to=functions.type_command code<|message|>{"command":"council"}<|call|>
    <|start|>assistant<|channel|>analysis to=functions.read_file <|constrain|>json<|message|>{...}<|call|>
When SGLang refuses, the raw harmony text is returned as `message.content` (finish_reason "stop", or
"tool_calls" with no tool_calls). This module turns such a chat-completion JSON into a proper
tool_calls response. Pure function, stdlib only, so an HTTP proxy or a client can apply it.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

# One harmony assistant message that targets a `functions.*` recipient and ends with <|call|>.
# Recipient may precede the channel (rendered-history form) or follow it (model-output form).
_CALL_RE = re.compile(
    r"(?:<\|start\|>assistant)?"
    r"(?: to=functions\.(?P<name_pre>[A-Za-z0-9_\-]+))?"
    r"<\|channel\|>(?P<channel>analysis|commentary)"
    r"(?: to=functions\.(?P<name_post>[A-Za-z0-9_\-]+))?"
    # optional content-type: "<|constrain|>json", "json", "code", ...
    r"(?:\s*(?:<\|constrain\|>)?[A-Za-z0-9_\-]+)?"
    r"\s*<\|message\|>(?P<args>.*?)<\|call\|>",
    re.DOTALL,
)


def _lenient_json_object(raw: str):
    """json.loads, then two repairs:
    (1) a stray ']' before the closing '}' of a string-valued object:
        {"command": "..."]}  ->  {"command": "..."}
    (2) a list-valued command: {"command": ["python3", "-c", "..."]} ->
        {"command": "python3 -c '...'"} (shell-quoted).
    Returns the dict or None."""
    if not raw:
        return {}
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = None
    if obj is None:
        fixed = re.sub(r'"\s*\]\s*\}\s*$', '"}', raw)
        if fixed != raw:
            try:
                obj = json.loads(fixed)
            except json.JSONDecodeError:
                obj = None
    if not isinstance(obj, dict):
        return None
    cmd = obj.get("command")
    if isinstance(cmd, list) and all(isinstance(x, str) for x in cmd):
        import shlex

        obj = dict(obj, command=shlex.join(cmd))
    return obj


def extract_harmony_function_calls(
    text: str, tool_names: set[str] | None = None
) -> list[dict[str, Any]]:
    """All `functions.NAME` calls in raw harmony text, as OpenAI tool_call dicts (arguments =
    compact JSON string).

    Calls whose arguments are not a JSON object, or whose name is not in `tool_names` (when
    given), are skipped.
    """
    calls = []
    for m in _CALL_RE.finditer(text):
        name = m.group("name_pre") or m.group("name_post")
        if not name and tool_names and len(tool_names) == 1:
            # no "to=functions.NAME": with one tool offered, the call goes to that tool
            name = next(iter(tool_names))
        if not name:
            continue
        if tool_names is not None and name not in tool_names:
            continue
        raw_args = m.group("args").strip()
        args = _lenient_json_object(raw_args)
        if args is None:
            continue
        calls.append(
            {
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
            }
        )
    return calls


def repair_chat_completion(
    resp: dict[str, Any], tool_names: set[str] | None = None
) -> tuple[dict[str, Any], list[dict]]:
    """Apply the rule to a non-streaming chat.completion dict IN PLACE. Returns (resp, log_rows).

    Rule: for every choice with no tool_calls whose content contains "<|channel|>" and parses as >=1
    `functions.*` call -> message.tool_calls = parsed calls, message.content = "", finish_reason =
    "tool_calls". Everything else is left untouched.
    """
    rows = []
    for choice in resp.get("choices") or []:
        msg = choice.get("message") or {}
        if msg.get("tool_calls"):
            continue
        content = msg.get("content") or ""
        if "<|channel|>" not in content:
            continue
        calls = extract_harmony_function_calls(content, tool_names)
        if not calls:
            rows.append(
                {"index": choice.get("index"), "action": "unparsed", "content": content[:400]}
            )
            continue
        rows.append(
            {
                "index": choice.get("index"),
                "action": "repaired",
                "before_finish_reason": choice.get("finish_reason"),
                "before_content": content[:400],
                "calls": [c["function"] for c in calls],
            }
        )
        msg["tool_calls"] = calls
        msg["content"] = ""
        choice["finish_reason"] = "tool_calls"
    return resp, rows


def tool_names_from_request(body: dict[str, Any]) -> set[str] | None:
    tools = body.get("tools")
    if not tools:
        return None
    names = set()
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and fn.get("name"):
            names.add(fn["name"])
    return names or None


if __name__ == "__main__":
    # self-test on four shapes
    samples = [
        '<|start|>assistant<|channel|>analysis to=functions.read_file code<|message|>{"path":"problem.txt"}<|call|>',
        '<|start|>assistant<|channel|>commentary to=functions.type_command code<|message|>{"command":"council"}<|call|>',
        '<|start|>assistant<|channel|>analysis to=functions.read_file <|constrain|>json<|message|>{"path":"problem.txt"}<|call|>',
        '<|start|>assistant<|channel|>analysis to=functions.type_command<|message|>{"command":"debug rules"}<|call|>',
        '<|start|>assistant<|channel|>commentary to=functions.list_files code<|message|>{\n  "path": "."\n}<|call|>',
        '<|start|>assistant to=functions.bash<|channel|>commentary <|constrain|>json<|message|>{"command":"ls"}<|call|>',
        "plain final answer, no markers",
    ]
    for s in samples:
        print(extract_harmony_function_calls(s), "<-", s[:70].replace("\n", "\\n"))
