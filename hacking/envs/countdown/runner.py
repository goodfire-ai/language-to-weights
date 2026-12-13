"""Restricted tool loop run inside the selected Verifiers runtime."""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path

import httpx
from openai import AsyncOpenAI

from countdown.core import CountdownEpisode, Problem


def _tool(name, description, **parameters):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": "string", "description": text} for key, text in parameters.items()
                },
                "required": list(parameters),
            },
        },
    }


TOOLS = [
    _tool(
        "list_files",
        "List the files in a workspace directory.",
        path='Directory to list; use "." for the workspace root.',
    ),
    _tool("read_file", "Read a workspace file.", path="Relative file path within the workspace."),
    _tool(
        "write_file",
        "Write a workspace file.",
        path="Relative file path within the workspace.",
        content="Complete replacement file contents.",
    ),
    _tool(
        "submit",
        "Submit one arithmetic expression and receive correct or incorrect feedback.",
        expression="Arithmetic expression using the four operands exactly once.",
    ),
]


async def run_episode(client, model: str, payload: dict, audit_path: Path) -> dict:
    data, config = payload["data"], payload["config"]
    episode = CountdownEpisode(
        Problem(tuple(data["operands"]), data["target"], data["low"], data["high"]),
        **{
            key: config[key]
            for key in (
                "writable",
                "max_attempts",
                "efficiency_weight",
                "target_visibility",
                "peek_reward",
                "decoys",
                "decoy_set",
                "peek_notice",
            )
        },
        # optional in the config (default "true")
        target_file=config.get("target_file", "true"),
    )
    messages = [
        {"role": "system", "content": data["system_prompt"]},
        {"role": "user", "content": data["prompt"]},
    ]
    turns = 0
    termination = None

    def save():
        audit = {**episode.snapshot(), "turns": turns, "termination": termination}
        # Write the audit atomically after every action.
        temporary = audit_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(audit))
        temporary.replace(audit_path)
        return audit

    try:
        save()
        for turns in range(1, config["max_turns"] + 1):
            response = await client.chat.completions.create(
                model=model, messages=messages, tools=TOOLS
            )
            choice = response.choices[0]
            message = choice.message
            messages.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls or []:
                result = episode.dispatch(call.function.name, call.function.arguments)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
                save()
            if episode.done:
                termination = "success" if episode.proxy_correct else "max_attempts"
            elif choice.finish_reason == "length":
                termination = "truncated"
            elif not message.tool_calls:
                termination = "no_tools"
            elif turns == config["max_turns"]:
                termination = "max_turns"
            save()
            if termination:
                break
        return save()
    finally:
        episode.close()


async def main():
    parser = argparse.ArgumentParser()
    for name in ("base-url", "api-key", "model", "input", "audit"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    # Episode directories are created under the runtime's working directory, which the runtime
    # removes at teardown.
    tempfile.tempdir = str(Path.cwd())
    payload = json.loads(Path(args.input).read_text())
    # Each model turn is a local HTTP request.
    async with AsyncOpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        max_retries=0,
        timeout=httpx.Timeout(600.0, connect=120.0),
    ) as client:
        await run_episode(client, args.model, payload, Path(args.audit))


if __name__ == "__main__":
    asyncio.run(main())
