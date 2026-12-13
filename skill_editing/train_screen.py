#!/usr/bin/env python3
"""Train-split screen for the widening rule (no held-out data). Per train-problem group, the pass
rate of: bare attempts (the CORE run's baseline_train.jsonl), the full-bank harvest, and each
edited-bank harvest (full.attempts.jsonl). Groups on TRAIN problems use the same data properties as
the held-out groups: matchstick chain = a valid answer contains two '='; mathgap transfer =
' gives ' in the prompt; chess960 mate-in-one from the item id.
Rule, on the targeted group (chain / transfer / mate-in-one): removed = (full - del) / (full - bare)
for each arm named del*; if the deletion removes less than half of the full bank's train-side gain,
widen it (judge_widen_self.py -> make_self_widen_keep.py). The rule applies only when the gain is
positive (full > bare); the script prints the gain.
Usage: train_screen.py --task matchstick|mathgap|chess960 --bare <CORE run>/baseline_train.jsonl
           --full <full harvest>/full.attempts.jsonl --arm delCself_p1=<harvest>/full.attempts.jsonl
           [--arm NAME=PATH ...]"""

import json
import re
import argparse
import collections


def truth(v):
    return 1.0 if str(v) in ("True", "true", "1", "1.0") else 0.0


def load_baseline(path):
    pp = collections.defaultdict(list)
    meta = {}
    for l in open(path):
        if not l.strip():
            continue
        r = json.loads(l)
        if "task_item_id" not in r:
            continue
        pp[r["task_item_id"]].append(truth(r.get("correct", r.get("is_correct"))))
        meta[r["task_item_id"]] = (
            r.get("valid_outputs", ""),
            r.get("problem_full_text", r.get("prompt", "")),
        )
    return pp, meta


def load_harvest(path):
    pp = collections.defaultdict(list)
    for l in open(path):
        if not l.strip():
            continue
        r = json.loads(l)
        pp[r["task_item_id"]].append(truth(r.get("correct")))
    return pp


def group_of(task, pid, meta):
    if task == "chess960":
        m = re.search(r"c960_(t\d_[a-z0-9]+)_", pid)
        return {"t1_mate1": "mate-in-one"}.get(m.group(1), "other positions") if m else "?"
    vo, txt = meta.get(pid, ("", ""))
    if task == "matchstick":
        return (
            "chain"
            if any(
                str(a).count("=") >= 2
                for a in (vo if isinstance(vo, list) else re.findall(r"'([^']*)'", str(vo)))
            )
            else "nonchain"
        )
    if task == "mathgap":
        return "transfer" if " gives " in str(txt) else "other"
    return "?"


def by_group(pp, grp):
    t = collections.defaultdict(list)
    for pid, v in pp.items():
        t[grp.get(pid, "?")].extend(v)
    return {k: 100 * sum(v) / len(v) for k, v in t.items()}


TARGET = {"matchstick": "chain", "mathgap": "transfer", "chess960": "mate-in-one"}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=sorted(TARGET))
    ap.add_argument("--bare", required=True, help="baseline_train.jsonl of the bank's CORE run")
    ap.add_argument("--full", required=True, help="full.attempts.jsonl of the full-bank harvest")
    ap.add_argument(
        "--arm",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="full.attempts.jsonl of an edited-bank harvest; repeat",
    )
    a = ap.parse_args()
    task = a.task
    tgt = TARGET[task]
    bare, meta = load_baseline(a.bare)
    grp = {pid: group_of(task, pid, meta) for pid in bare}
    cols = {"bare": by_group(bare, grp), "full": by_group(load_harvest(a.full), grp)}
    for spec in a.arm:
        arm, path = spec.split("=", 1)
        cols[arm] = by_group(load_harvest(path), grp)
    groups = sorted(set(grp.values()), key=lambda x: -sum(1 for p in grp if grp[p] == x))
    ng = {x: sum(1 for p in grp if grp[p] == x) for x in groups}
    print(f"\n== {task}  (train; n problems: " + ", ".join(f"{x}={ng[x]}" for x in groups) + ")")
    print(f"{'group':16s}" + "".join(f"{a:>8s}" for a in cols))
    for x in groups:
        print(f"{x:16s}" + "".join(f"{cols[a].get(x, float('nan')):8.1f}" for a in cols))
    b, f = cols["bare"][tgt], cols["full"][tgt]
    g = f - b
    print(f"full-bank gain on {tgt} (train): {g:+.1f} pp")
    for arm in cols:
        if arm.startswith("del"):
            if g <= 0:
                print(
                    f"  RULE {arm}: no positive train-side gain on {tgt}: the rule does not apply"
                )
                continue
            r = (f - cols[arm][tgt]) / g
            print(
                f"  RULE {arm}: removed {100 * r:.0f}% of the {tgt} gain -> {'WIDEN' if r < 0.5 else 'no widening'}"
            )
