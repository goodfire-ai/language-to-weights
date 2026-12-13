#!/usr/bin/env python3
"""Family labelling by the task model. The model whose bank it is labels its own insights (qwen27b
banks -> Qwen3.8-27B, oss120b banks -> gpt-oss-120b, each at the sampling settings of its CORE
runs), served behind an OpenAI-compatible endpoint. The prompt gives the written family rules of the
task (judge_families.RULES) and the 25 insights; the model assigns each insight to one family or to
'other'. VOTES calls per bank, majority label per insight (ties -> 'other'). Reads every bank dump
<cell>.json in $L2W_BANKS_DIR (rep_banks.py) whose cell names --model-tag.
Outputs in --out: <cell>_SELF.json (every raw vote + the majority),
self_labels_summary.md, agreement.md. If $L2W_BANKS_DIR/labels_final.json (optional
reference labels, {cell: {position: family}}) exists, agreement.md reports per-insight
agreement and Cohen's kappa against it.
Usage: judge_rep_banks_self.py --model-tag qwen27b|oss120b --engines url1,url2 --out DIR [--votes 3]
           [--conc 8]"""

import json
import os
import sys
import argparse
import collections
import concurrent.futures as cf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_families import RULES, jparse, kappa
from openai import OpenAI

RB = os.environ.get("L2W_BANKS_DIR", "banks")
ap = argparse.ArgumentParser()
ap.add_argument("--model-tag", required=True, choices=["qwen27b", "oss120b"])
ap.add_argument("--engines", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--votes", type=int, default=3)
ap.add_argument("--conc", type=int, default=8)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
urls = [u for u in a.engines.split(",") if u]
clients = [OpenAI(base_url=u, api_key="-", timeout=3600.0, max_retries=2) for u in urls]
if a.model_tag == "qwen27b":
    SAMP = dict(
        temperature=1.0,
        top_p=0.95,
        max_tokens=32768,
        extra_body={"top_k": 20, "chat_template_kwargs": {"reasoning_effort": "low"}},
    )
else:
    SAMP = dict(
        temperature=1.0, top_p=1.0, max_tokens=32768, extra_body={"reasoning_effort": "high"}
    )
sysA = (
    "You are labeling short strategy notes ('insights') that an AI model wrote for itself while practicing a task. Assign EACH insight to exactly one "
    'family from the list, by what the insight prescribes the model to do. Use \'other\' only if none applies. Output JSON only: {"labels": {"1": "<family letter or other>", ... "25": ...}}.'
)
final = (
    json.load(open(f"{RB}/labels_final.json")) if os.path.exists(f"{RB}/labels_final.json") else {}
)


def one(i, msgs):
    c = clients[i % len(clients)]
    m = c.models.list().data[0].id
    r = c.chat.completions.create(model=m, messages=msgs, **SAMP)
    return {
        "vote": i,
        "model": m,
        "content": r.choices[0].message.content or "",
        "usage": getattr(r, "usage", None) and r.usage.model_dump(),
    }


jobs = []
for p in sorted(os.listdir(RB)):
    if not p.endswith(".json") or p.startswith("labels"):
        continue
    b = json.load(open(f"{RB}/{p}"))
    if f"__{a.model_tag}__" not in b["cell"]:
        continue
    rules = RULES[b["task"]]
    listing = "\n".join(f"{r['position']}. {r['text']}" for r in b["insights"])
    famtxt = "\n".join(f"- {k}: {v}" for k, v in rules.items())
    msgs = [
        {"role": "system", "content": sysA},
        {
            "role": "user",
            "content": f"TASK: {b['task']}\n\nFAMILIES:\n{famtxt}\n\nINSIGHTS:\n{listing}",
        },
    ]
    jobs.append((b["cell"], b["task"], msgs))
print(f"{len(jobs)} banks x {a.votes} votes on {len(urls)} engines", flush=True)
summary = []
agree_lines = [
    "# Task-model labels vs reference labels (labels_final.json, optional)",
    "",
    "| bank | agree | kappa | task-model family sizes | reference family sizes | task-model minus reference / reference minus task-model (positions) |",
    "|---|---|---|---|---|---|",
]
with cf.ThreadPoolExecutor(a.conc) as ex:
    for cell, task, msgs in jobs:
        votes = list(ex.map(lambda i: one(i, msgs), range(a.votes)))
        per = collections.defaultdict(list)
        for v in votes:
            d = jparse(v["content"]) or {}
            for k, val in (d.get("labels") or {}).items():
                try:
                    per[int(k)].append(str(val).strip())
                except ValueError:
                    pass
        rules = RULES[task]
        maj = {}
        for pos in range(1, 26):
            c = collections.Counter(per.get(pos, []))
            top = c.most_common()
            maj[pos] = top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else "other"
            if maj[pos] not in list(rules) + ["other"]:
                maj[pos] = "other"
        json.dump(
            {
                "cell": cell,
                "task": task,
                "model_tag": a.model_tag,
                "votes": votes,
                "per_position_votes": {str(k): v for k, v in per.items()},
                "majority": {str(k): v for k, v in maj.items()},
            },
            open(f"{a.out}/{cell}_SELF.json", "w"),
            indent=1,
        )
        sizes = {f: sorted(i for i, l in maj.items() if l == f) for f in list(rules) + ["other"]}
        summary.append((cell, sizes))
        print(cell, {f: len(v) for f, v in sizes.items()}, flush=True)
        fin = final.get(cell)
        if fin:
            A = [maj[i] for i in range(1, 26)]
            B = [str(fin.get(str(i), "other")) for i in range(1, 26)]
            kap, po = kappa(A, B)
            fs = {
                f: sorted(i for i in range(1, 26) if B[i - 1] == f) for f in list(rules) + ["other"]
            }
            diffs = (
                "; ".join(
                    f"{f}: +{sorted(set(sizes[f]) - set(fs[f]))} -{sorted(set(fs[f]) - set(sizes[f]))}"
                    for f in rules
                    if set(sizes[f]) != set(fs[f])
                )
                or "identical"
            )
            agree_lines.append(
                f"| {cell} | {100 * po:.0f}% | {kap:.2f} | {', '.join(f'{f}:{len(v)}' for f, v in sizes.items() if v)} | {', '.join(f'{f}:{len(v)}' for f, v in fs.items() if v)} | {diffs} |"
            )
        else:
            agree_lines.append(
                f"| {cell} | n/a (no reference labels) | | {', '.join(f'{f}:{len(v)}' for f, v in sizes.items() if v)} | | |"
            )
with open(f"{a.out}/self_labels_summary.md", "w") as f:
    f.write(
        f"# Task-model ({a.model_tag}) labels of its own banks (rules given, {a.votes} votes, majority)\n\n| bank | family: positions |\n|---|---|\n"
    )
    for cell, sizes in summary:
        f.write(f"| {cell} | " + "; ".join(f"{k}: {v}" for k, v in sizes.items() if v) + " |\n")
open(f"{a.out}/agreement.md", "w").write("\n".join(agree_lines) + "\n")
print("DONE", flush=True)
