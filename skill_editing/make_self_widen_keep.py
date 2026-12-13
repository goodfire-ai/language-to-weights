#!/usr/bin/env python3
"""Keep-sets for the widened skill edit, for banks where the widening rule fired on the first-pass
deletion (train_screen.py): delete the task-model family UNION the task-model widening set W
($L2W_LABELS_DIR/self_widen_<model>/<bank>_Wself.json, judge_widen_self.py). The control is
count-matched: keep the min(|F|, 25-|F|) most-used insights of F (F = family + W). Arms:
del<fam>xself_<bank>, keep<fam>xself_<bank>, written to keep/ next to this script; source run copied
from the bank's first-pass keep-set (make_self_keep.py).
Usage: make_self_widen_keep.py <bank> [...]      (bank = <task>__<model>__<s1|rep2|rep3>)"""

import json
import sys
import os

A = os.path.dirname(os.path.abspath(__file__))
RB = os.environ.get("L2W_BANKS_DIR", "banks")
SL = os.environ.get("L2W_LABELS_DIR", "labels")
FAM = {"matchstick": "C", "mathgap": "T", "chess960": "M"}
out = []
for bank in sys.argv[1:]:
    task, model, rep = bank.split("__")
    fam = FAM[task]
    sfx = {"s1": "p1"}.get(rep, rep)
    b = json.load(open(f"{RB}/{bank}.json"))
    ins = {i["position"]: i for i in b["insights"]}
    W = json.load(open(f"{SL}/self_widen_{model}/{bank}_Wself.json"))
    F = sorted(set(W["family_positions_self"]) | set(W["widen_majority"]))
    tmpl = json.load(open(f"{A}/keep/{task}__{model}__del{fam}self_{sfx}.json"))

    def write(arm, deleted, definition):
        kept = [p for p in range(1, 26) if p not in deleted]
        cell = f"{task}__{model}__{arm}"
        d = {
            "cell": cell,
            "task": task,
            "model": model,
            "block": tmpl["block"],
            "source_run": tmpl["source_run"],
            "rep": tmpl["rep"],
            "definition": definition,
            "labels": "task-model labels + task-model widening set W (judge_widen_self.py, majority vote)",
            "deleted_positions": deleted,
            "deleted_ids": [ins[p]["id"] for p in deleted],
            "deleted_uses": sum(ins[p]["uses"] for p in deleted),
            "kept_positions": kept,
            "kept_ids": [ins[p]["id"] for p in kept],
            "kept_uses": sum(ins[p]["uses"] for p in kept),
            "deleted_texts": [ins[p]["text"] for p in deleted],
            "kept_texts": [ins[p]["text"] for p in kept],
        }
        json.dump(d, open(f"{A}/keep/{cell}.json", "w"), indent=1)
        out.append(f"{A}/keep/{cell}.json")

    write(
        f"del{fam}xself_{sfx}",
        F,
        f"widened (the train rule fired on del{fam}self): delete task-model {fam} {W['family_positions_self']} + task-model W {W['widen_majority']}; no refill",
    )
    n = min(len(F), 25 - len(F))
    keep = sorted(sorted(F, key=lambda p: -ins[p]["uses"])[:n])
    write(
        f"keep{fam}xself_{sfx}",
        [p for p in range(1, 26) if p not in keep],
        f"widened, count-matched control: keep the {n} most-used of task-model {fam}+W {keep}",
    )
    print(
        f"{bank}: F+W={F} -> del{fam}xself_{sfx} (keeps {25 - len(F)}), keep{fam}xself_{sfx} (keeps {n})"
    )
print("\n".join(out))
