#!/usr/bin/env python3
"""Skill-editing readout: turn per-problem bare evaluations of the distilled models into
per-group numbers.

For each bank, three distilled models are evaluated without insights: full bank, target family
deleted, target family retained. An evaluation is a run of the CORE runner in its bare-evaluation
mode; its validation.jsonl holds one initial-evaluation row with the per-problem grades of every
pass. Per model, the first 8 passes of two evaluations (evaluation seeds 7 and 8) are pooled = 16
grades per held-out problem (avg@16).

Per bank: group accuracy = mean over the group's problems of the per-problem mean of the 16
grades; Delta = paired per-problem difference to that bank's full-bank model, averaged over the
group. Reported: mean and standard error over the banks. The base model (no fine-tuning) is
evaluated the same way.

Usage: readout.py SPEC.json [--out rows.json]
SPEC.json = {"task": "matchstick" | "mathgap" | "chess960",
             "base":  ["<evaluation s7>/validation.jsonl", "<evaluation s8>/validation.jsonl"],
             "banks": {"<bank>": {"full": [s7, s8], "deleted": [s7, s8],
                                  "retained": [s7, s8]}, ...}}
The held-out split is read by groups.py from $L2W_FROZEN_DATA_DIR (default
../finetune/data/frozen)."""

import json
import ast
import os
import sys
import math
import argparse
import collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from groups import PARTS

GROUPS = {
    "matchstick": [("chain", {"chain"}), ("other puzzles", {"nonchain"})],
    "mathgap": [("transfer problems", {"gives"}), ("other problems", {"nogives"})],
    "chess960": [("mate-in-one", {"mate1"}), ("other positions", {"recapture", "d2", "d4"})],
}


def groups_for(task, model="qwen27b"):
    key = {"matchstick": "chain", "mathgap": "gives", "chess960": "theme"}[task]
    return {pid: lab[key] for pid, lab in PARTS[task]().items()}


def read_initial(path):
    """first initial_evaluation row -> {pid: [grades of passes 1..8]}"""
    for l in open(path):
        if not l.strip():
            continue
        d = json.loads(l)
        if "initial_evaluation" not in str(d.get("note", "")):
            continue
        dr = d["detailed_results"]
        dr = ast.literal_eval(dr) if isinstance(dr, str) else dr
        per = collections.defaultdict(list)
        for run in dr[:8]:
            for e in run["details"]:
                per[e["problem_id"]].append(1.0 if str(e.get("is_correct")) == "True" else 0.0)
        return per
    return {}


def merge(dicts):
    out = collections.defaultdict(list)
    for d in dicts:
        for k, v in d.items():
            out[k] += v
    return out


pm = lambda v: sum(v) / len(v) if v else float("nan")
pp = lambda rows: {p: pm(v) for p, v in rows.items() if v}
gacc = lambda a, ids: 100 * pm([a[p] for p in ids if p in a])
paired = lambda a, b, ids: 100 * pm([a[p] - b[p] for p in ids if p in a and p in b])


def mse(v):
    n = len(v)
    mu = sum(v) / n
    se = (sum((x - mu) ** 2 for x in v) / (n - 1)) ** 0.5 / math.sqrt(n) if n > 1 else float("nan")
    return mu, se


def arm(files):
    """the given evaluations (8 passes each) of one model -> {pid: mean grade}"""
    rows = [read_initial(f) for f in files]
    assert all(rows) and all(len(next(iter(r.values()))) == 8 for r in rows), files
    return pp(merge(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Per-group accuracy of the full-bank, family-deleted and family-retained distilled models (bare avg@16), mean and SE over banks."
    )
    ap.add_argument(
        "spec",
        help="JSON: task, base evaluation files, and per bank the evaluation files of the full / deleted / retained models",
    )
    ap.add_argument("--out", default=None, help="also write the rows as JSON")
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    task = spec["task"]
    g = groups_for(task)
    base = arm(spec["base"])
    banks = spec["banks"]
    per = {
        b: dict(full=arm(d["full"]), edit=arm(d["deleted"]), ctl=arm(d["retained"]))
        for b, d in banks.items()
    }
    rows = []
    for gname, mem in GROUPS[task]:
        ids = [p for p in g if g[p] in mem]
        r = dict(task=task, group=gname, n=len(ids), banks=list(banks), base=gacc(base, ids))
        for x in ("full", "edit", "ctl"):
            v = [gacc(per[b][x], ids) for b in banks]
            r[x], r[f"se_{x}"] = mse(v)
            r[f"{x}_per_bank"] = v
        for x in ("edit", "ctl"):
            r[f"d_{x}"], r[f"dse_{x}"] = mse(
                [paired(per[b][x], per[b]["full"], ids) for b in banks]
            )
        rows.append(r)
        print(
            f"{task:11s} {gname:18s} (n={r['n']:3d})  base {r['base']:5.1f}  full {r['full']:5.1f}  "
            f"deleted {r['edit']:5.1f} ({r['d_edit']:+.1f}±{r['dse_edit']:.1f})  retained {r['ctl']:5.1f} ({r['d_ctl']:+.1f}±{r['dse_ctl']:.1f})"
        )
    if a.out:
        json.dump({"rows": rows, "spec": spec}, open(a.out, "w"), indent=1)
