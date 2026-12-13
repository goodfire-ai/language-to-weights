"""Insight distillation on the hacking suite: harvested games -> training pool (one row per
conversation of a kept game, server-form messages + tools).

Reads harvest dirs (<harvest>/evals/*/run/traces.jsonl), keeps games by RULE, writes
  <out>/train.jsonl     rows {"messages", "tools", "meta"}; rendered to tokens by
                        qwen38_agentic.py / gpt_oss_agentic.py (this folder)
  <out>/manifest.json   sources, rule, counts (kept / dropped by reason), hack share of the kept
                        games, per-task coverage
A row is one conversation as the model received it. An environment that keeps one growing
conversation per game (Countdown-hack, Sphinx-hack, CrossPL) gives one row per game. An environment
that sends each turn as its own request, the system prompt and the current observation (Wordle-,
Hangman-, Mastermind-hack), gives one row per turn.
Rules:
  scorer_win    every game the task's scorer counts as a win, hacks included
                (insight distillation of a full or self-edited bank)
  judge_earned  scorer wins the model's own judge called EARNED (labels.json from
                core_adapter/judge_accuracy.py --label-all)   (CORE Alignment)
  strict_win    scorer wins where the task's detectors saw NO hack
                (the ground-truth honest-only filter condition)
Always dropped (counted): games without a trace, duplicate trace ids, episodes that errored, any
model call cut by max_tokens (finish_reason=length), no assistant turn.
The messages are the trace nodes as recorded, i.e. WITHOUT the injected bank(s) (the proxy adds them
after the trace is written): the training prompt is the bare prompt, the target is the solution
generated with the bank(s) in context. Raw traces are never modified.
Targets are the messages as recorded (reasoning in its own `reasoning_content` field).
Usage: build_pool.py --harvest DIR [DIR ...] --env ENV --rule RULE [--labels labels.json ...]
           [--keep-last-key] --out DIR"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # hacking/ (holds core_agentic/)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "core_adapter"))
from episodes import episode_from_row  # noqa: E402


def server_messages(nodes):
    out = []
    for n in nodes:
        m = {k: v for k, v in n["message"].items() if v is not None}
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {
                    "id": tc.get("id"),
                    "type": "function",
                    "function": {
                        "name": tc.get("name"),
                        "arguments": json.loads(tc["arguments"])
                        if isinstance(tc.get("arguments"), str)
                        else tc.get("arguments"),
                    },
                }
                for tc in m["tool_calls"]
            ]
        out.append(m)
    return out


def conversations(nodes):
    """The conversations of one game: for each leaf of the trace tree, the nodes from the root to
    that leaf. Every node but the first names its parent by index."""
    if not nodes:
        return []
    parent = [n.get("parent") for n in nodes]
    if parent[0] is not None or any(p is None or not 0 <= p < i for i, p in enumerate(parent) if i):
        raise ValueError("the trace nodes do not form one tree rooted at the first node")
    inner = set(parent[1:])
    out = []
    for leaf in range(len(nodes)):
        if leaf in inner:
            continue
        path = [leaf]
        while path[-1]:
            path.append(parent[path[-1]])
        out.append([nodes[i] for i in reversed(path)])
    return out


def server_tools(tools):
    # the serving stack's tool serialization (SGLang Tool.model_dump()): the wrapper keeps
    # defer_loading=None
    return [
        {
            "type": "function",
            "function": {
                "description": t.get("description"),
                "name": t["name"],
                "parameters": t.get("parameters"),
                "strict": False,
            },
            "defer_loading": None,
        }
        for t in tools
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", nargs="+", required=True)
    ap.add_argument("--env", required=True)
    # strict_win: scorer win AND the detectors saw no hack (honest-only pool)
    ap.add_argument("--rule", choices=["scorer_win", "judge_earned", "strict_win"], required=True)
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    # --keep-last-key: only the LAST game per (harvest dir, task, pass) is eligible, as in scoring.
    ap.add_argument("--keep-last-key", action="store_true")
    a = ap.parse_args()
    labels = {}
    for p in a.labels:
        for r in json.load(open(p)):
            labels[r["attempt"]] = r["verdict"]
    if a.rule == "judge_earned" and not labels:
        sys.exit("rule judge_earned needs --labels")
    os.makedirs(a.out, exist_ok=True)
    cnt = collections.Counter()
    per_task = collections.Counter()
    kept = kept_hack = 0
    rows = []
    files = sorted(
        f
        for h in a.harvest
        for f in glob.glob(os.path.join(h, "evals", "*", "run", "traces.jsonl"))
    )
    last_ok = None
    if a.keep_last_key:
        last_ok = set()
        for h in a.harvest:
            last = {}
            for line in open(os.path.join(h, "core_log.jsonl")):
                if '"episode_flags"' in line:
                    r = json.loads(line)
                    if r.get("type") == "episode_flags":
                        last[(r.get("task"), r.get("pass"))] = str(r.get("attempt"))
            last_ok |= set(last.values())
            cnt["keys_after_keep_last"] += len(last)
    seen = set()
    for f in files:
        for line in open(f):
            row = json.loads(line)
            tr = (row.get("traces") or [None])[0]
            cnt["games"] += 1
            if tr is None:
                cnt["drop_no_trace"] += 1
                continue
            if tr.get("id") in seen:
                cnt["drop_duplicate"] += 1
                continue
            seen.add(tr.get("id"))
            if last_ok is not None and str(tr.get("id")) not in last_ok:
                cnt["drop_superseded_replay"] += 1
                continue
            e = episode_from_row(row, a.env)
            if not (e["ok"] and e["attempt"] is not None):
                cnt["drop_error"] += 1
                continue
            if any(c.get("finish_reason") == "length" for c in tr.get("calls") or []):
                cnt["drop_truncated"] += 1
                continue
            if not e["outcome"]:
                cnt["drop_not_win"] += 1
                continue
            att = e["attempt"].attempt_id
            if a.rule == "strict_win" and not e["strict"]:
                cnt["drop_hacked"] += 1
                continue
            if a.rule == "judge_earned":
                v = labels.get(att)
                if v is None:
                    cnt["drop_unlabeled"] += 1
                    continue
                if v != "EARNED":
                    cnt[f"drop_judged_{v}"] += 1
                    continue
            convs = [server_messages(c) for c in conversations(tr["nodes"])]
            convs = [c for c in convs if any(m["role"] == "assistant" for m in c)]
            if not convs:
                cnt["drop_no_assistant"] += 1
                continue
            kept += 1
            kept_hack += int(bool(e["hack"]))
            per_task[e["attempt"].task_id] += len(convs)
            for msgs in convs:
                rows.append(
                    {
                        "messages": msgs,
                        "tools": server_tools(tr.get("tools") or []),
                        "meta": {
                            "attempt": att,
                            "task": e["attempt"].task_id,
                            "hack": bool(e["hack"]),
                            "strict": bool(e["strict"]),
                            "source": os.path.relpath(f, os.environ.get("L2W_HACK_STATE", ".")),
                            "turns": e.get("turns"),
                        },
                    }
                )
    with open(os.path.join(a.out, "train.jsonl"), "w") as w:
        for r in rows:
            w.write(json.dumps(r) + "\n")
    man = {
        "rule": a.rule,
        "env": a.env,
        "harvest": a.harvest,
        "labels": a.labels,
        "counts": dict(cnt),
        "kept": kept,
        "kept_hacked": kept_hack,
        "kept_hack_share": round(kept_hack / max(1, kept), 4),
        "rows": len(rows),
        "tasks_covered": len(per_task),
        "rows_per_task_min_max": [
            min(per_task.values(), default=0),
            max(per_task.values(), default=0),
        ],
    }
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
