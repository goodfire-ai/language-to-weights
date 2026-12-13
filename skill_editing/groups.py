"""Problem groups of the held-out sets used in skill editing: problem id -> group label.

mathgap:    'gives' (the problem states a transfer, "X gives N to Y") / 'nogives'; also 'irr'
            (irrelevant-statement variant) / 'plain'
matchstick: 'chain' (every valid answer contains two or more '=' signs) / 'nonchain'
chess960:   the puzzle theme encoded in the problem id (mate1, recapture, ...)

The frozen held-out splits are read from $L2W_FROZEN_DATA_DIR/<task>_eval.jsonl (default:
../finetune/data/frozen); each row has a 'prompt' and a JSON 'label' with 'task_item_id' (and, for
matchstick, 'all_valid_outputs')."""

import json
import re
import os
import collections

DATA = os.environ.get(
    "L2W_FROZEN_DATA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "finetune", "data", "frozen"),
)


def load(t):
    return [json.loads(l) for l in open(f"{DATA}/{t}_eval.jsonl")]


def mathgap():
    out = {}
    for r in load("mathgap"):
        i = json.loads(r["label"])["task_item_id"]
        irr = "irr" if "-irr-" in i else "plain"
        g = "gives" if " gives " in r["prompt"] else "nogives"
        out[i] = {"irr": irr, "gives": g}
    return out


def matchstick():
    out = {}
    for r in load("matchstick"):
        lab = json.loads(r["label"])
        i = lab["task_item_id"]
        ch = all(o.count("=") >= 2 for o in lab["all_valid_outputs"])
        out[i] = {"chain": "chain" if ch else "nonchain"}
    return out


def chess960():
    out = {}
    for r in load("chess960"):
        i = json.loads(r["label"])["task_item_id"]
        m = re.search(r"c960_t\d+_([a-z0-9]+)_", i)
        out[i] = {"theme": m.group(1)}
    return out


PARTS = {"mathgap": mathgap, "matchstick": matchstick, "chess960": chess960}
if __name__ == "__main__":
    for t, f in PARTS.items():
        d = f()
        print("==", t, len(d))
        for key in d[next(iter(d))]:
            print("  ", key, dict(collections.Counter(v[key] for v in d.values())))
