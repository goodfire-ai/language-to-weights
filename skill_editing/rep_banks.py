#!/usr/bin/env python3
"""Dump the 25 displayed insights of one CORE run's bank: the bank that skill editing
labels and edits.

Order = the list the full-bank harvest showed the model (lesson_ids in
<harvest>/full.attempts.jsonl; one distinct set of 25 per harvest, asserted); text and use counts
from the run's checkpoint.json. Writes $L2W_BANKS_DIR/<cell>.json and <cell>.txt (numbered list),
with <cell> = <task>__<model>__<bank>, e.g. matchstick__qwen27b__rep2 (model: qwen27b | oss120b;
bank: s1 | rep2 | rep3).
Usage: rep_banks.py --cell <task>__<model>__<bank> --run <CORE run dir>
           --harvest <full-bank harvest dir>"""

import json
import os
import argparse
import collections

OUT = os.environ.get("L2W_BANKS_DIR", "banks")
ap = argparse.ArgumentParser()
ap.add_argument("--cell", required=True, help="<task>__<model>__<bank>")
ap.add_argument("--run", required=True, help="CORE run dir (checkpoint.json)")
ap.add_argument("--harvest", required=True, help="full-bank harvest dir (full.attempts.jsonl)")
a = ap.parse_args()
# (task, model, bank): (CORE run dir, harvest dir)
CELLS = {tuple(a.cell.split("__")): (os.path.abspath(a.run), os.path.abspath(a.harvest))}
os.makedirs(OUT, exist_ok=True)
for (task, model, rep), (run, hd) in CELLS.items():
    sets = collections.Counter()
    order = None
    n = 0
    for l in open(f"{hd}/full.attempts.jsonl"):
        if not l.strip():
            continue
        r = json.loads(l)
        ids = r.get("lesson_ids") or []
        n += 1
        sets[frozenset(ids)] += 1
        if order is None:
            order = list(ids)
    assert len(sets) == 1 and len(order) == 25, (hd, {len(k): v for k, v in sets.items()})
    ck = json.load(open(f"{run}/checkpoint.json"))
    L = {x["lesson_id"]: x for x in ck["memory_lessons"]}
    rows = [
        {
            "position": i + 1,
            "id": lid,
            "text": L[lid]["text"],
            "uses": L[lid].get("uses", 0),
            "wins": L[lid].get("wins", 0),
        }
        for i, lid in enumerate(order)
    ]
    cell = f"{task}__{model}__{rep}"
    json.dump(
        {
            "cell": cell,
            "task": task,
            "model": model,
            "rep": rep,
            "source_run": run,
            "harvest": hd,
            "attempts": n,
            "n_lessons_source": len(L),
            "insights": rows,
        },
        open(f"{OUT}/{cell}.json", "w"),
        indent=1,
    )
    with open(f"{OUT}/{cell}.txt", "w") as f:
        for r in rows:
            f.write(f"{r['position']}. {r['text']}\n")
    print(
        f"{cell:28s} attempts={n} bank={len(L)} displayed=25 uses(sum)={sum(r['uses'] for r in rows)}"
    )
