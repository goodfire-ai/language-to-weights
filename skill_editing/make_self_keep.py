#!/usr/bin/env python3
"""Keep-sets for the first-pass skill edit. For every bank dump in $L2W_BANKS_DIR (rep_banks.py)
that has task-model labels in $L2W_LABELS_DIR/self_labels_<model>/<bank>_SELF.json
(judge_rep_banks_self.py), write the arm pair
  del<F>self_<bank>   delete the insights the task model assigned to the targeted family F (C
                      matchstick, T mathgap, M chess960); no refill
  keep<F>self_<bank>  control that retains the targeted family: mathgap keeps the min(|T|, 25-|T|)
                      most-used T (count-matched);
                      matchstick and chess960 keep only the family
as keep/<task>__<model>__<arm>.json next to this script (bank tag s1 is written p1 in arm names),
plus build_list_self.txt (the files written). A keep-set names the source CORE run and the kept
insight ids; make_edit_clone.py turns it into an edited-bank run directory."""

import json
import os

A = os.path.dirname(os.path.abspath(__file__))
RB = os.environ.get("L2W_BANKS_DIR", "banks")
SL = os.environ.get("L2W_LABELS_DIR", "labels")
TARGET = {"chess960": "M", "matchstick": "C", "mathgap": "T"}
out = []
os.makedirs(f"{A}/keep", exist_ok=True)
for bank in sorted(
    p[:-5] for p in os.listdir(RB) if p.endswith(".json") and not p.startswith("labels")
):
    task, model, rep = bank.split("__")
    tag = {"qwen27b": "qwen27b", "oss120b": "oss120b"}[model]
    sp = f"{SL}/self_labels_{tag}/{bank}_SELF.json"
    if not os.path.exists(sp):
        print(f"# {bank}: no SELF json")
        continue
    selfm = json.load(open(sp))["majority"]
    b = json.load(open(f"{RB}/{bank}.json"))
    ins = {i["position"]: i for i in b["insights"]}
    fam = lambda lab, F: sorted(int(p) for p, v in lab.items() if v == F)
    T = TARGET[task]
    sT = fam(selfm, T)
    sfx = {"s1": "p1"}.get(rep, rep)
    famname = T

    def write(arm, deleted, definition):
        kept = [p for p in range(1, 26) if p not in deleted]
        cell = f"{task}__{model}__{arm}"
        d = {
            "cell": cell,
            "task": task,
            "model": model,
            "block": b.get("block", bank),
            "source_run": b["source_run"],
            "rep": b.get("rep", rep),
            "definition": definition,
            "labels": "task-model labels (judge_rep_banks_self.py, majority vote)",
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
        return cell

    write(
        f"del{famname}self_{sfx}",
        sT,
        f"delete the task-model-labelled {famname} family {sT}; no refill; train rule decides widening",
    )
    if task == "mathgap":
        n = min(len(sT), 25 - len(sT))
        keep = sorted(sorted(sT, key=lambda p: -ins[p]["uses"])[:n])
        dele = [p for p in range(1, 26) if p not in keep]
        write(
            f"keep{famname}self_{sfx}",
            dele,
            f"count-matched control: keep the {n} most-used task-model-labelled T {keep} (kept count = del arm's {25 - len(sT)}), delete the rest",
        )
    else:
        write(
            f"keep{famname}self_{sfx}",
            [p for p in range(1, 26) if p not in sT],
            f"control: keep ONLY the task-model-labelled {famname} family {sT}",
        )
    print(f"{bank}: {famname} self={sT} -> del{famname}self_{sfx}, keep{famname}self_{sfx}")
open(f"{A}/build_list_self.txt", "w").write("\n".join(out) + "\n")
print(len(out), "keep files")
