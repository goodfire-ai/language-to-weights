#!/usr/bin/env python3
"""Widening pass by the task model. Run for a bank when the train-split screen (train_screen.py)
shows that deleting the labelled family removed less than half of the targeted group's train-side
gain. Family = the task model's own majority labels (<bank>_SELF.json); the same model is asked
which REMAINING insights still prescribe, enable or hint at the family's skill. VOTES samples; a
position is added when it is named in >= ceil(votes/2) votes. Output <out>/<bank>_Wself.json (raw
votes + majority). Uses the training split only; touches no held-out data.
Reads bank dumps from $L2W_BANKS_DIR and labels from $L2W_LABELS_DIR/self_labels_<model-tag>/; --out
is $L2W_LABELS_DIR/self_widen_<model-tag>.
Usage: judge_widen_self.py --model-tag qwen27b|oss120b --engines url1,url2 --out DIR [--votes 3]
           [--banks b1 b2 ...]"""

import json
import os
import sys
import argparse
import collections
import concurrent.futures as cf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_families import RULES, jparse
from openai import OpenAI

RB = os.environ.get("L2W_BANKS_DIR", "banks")
SL = os.environ.get("L2W_LABELS_DIR", "labels")
ap = argparse.ArgumentParser()
ap.add_argument("--model-tag", required=True, choices=["qwen27b", "oss120b"])
ap.add_argument("--engines", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--votes", type=int, default=3)
ap.add_argument("--banks", nargs="*", default=None)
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
FAM = {"matchstick": "C", "mathgap": "T", "chess960": "M"}
sysW = (
    "You are auditing short strategy notes ('insights') an AI model wrote for itself while practicing a task. A family of insights has already been "
    "labelled by a rule. The remaining insights are listed. Identify EVERY remaining insight that still prescribes, enables or hints at the SAME skill "
    "as the family rule (even indirectly, e.g. by telling the model to question the structure the skill changes, or by giving the skill as an example). "
    'Be inclusive: if a remaining insight would plausibly let the model rediscover the skill, include it. Output JSON only: {"widen": [numbers], "why": {"<n>": "<short reason>"}}.'
)


def one(i, msgs):
    c = clients[i % len(clients)]
    m = c.models.list().data[0].id
    r = c.chat.completions.create(model=m, messages=msgs, **SAMP)
    return {"vote": i, "model": m, "content": r.choices[0].message.content or ""}


banks = a.banks or [
    p[:-10]
    for p in sorted(os.listdir(f"{SL}/self_labels_{a.model_tag}"))
    if p.endswith("_SELF.json")
]
for bank in banks:
    b = json.load(open(f"{RB}/{bank}.json"))
    task = b["task"]
    fam = FAM[task]
    selfm = {
        int(k): v
        for k, v in json.load(open(f"{SL}/self_labels_{a.model_tag}/{bank}_SELF.json"))[
            "majority"
        ].items()
    }
    fam_pos = sorted(p for p, l in selfm.items() if l == fam)
    rest = [r for r in b["insights"] if r["position"] not in fam_pos]
    listing = "\n".join(f"{r['position']}. {r['text']}" for r in rest)
    msgs = [
        {"role": "system", "content": sysW},
        {
            "role": "user",
            "content": f"TASK: {task}\n\nFAMILY RULE ({fam}): {RULES[task][fam]}\n\nREMAINING INSIGHTS (not in the family):\n{listing}",
        },
    ]
    with cf.ThreadPoolExecutor(a.votes) as ex:
        votes = list(ex.map(lambda i: one(i, msgs), range(a.votes)))
    cnt = collections.Counter()
    for v in votes:
        d = jparse(v["content"]) or {}
        v["parsed"] = d
        for n in d.get("widen") or []:
            try:
                cnt[int(n)] += 1
            except Exception:
                pass
    need = (a.votes + 1) // 2
    widen = sorted(p for p, c in cnt.items() if c >= need and p in {r["position"] for r in rest})
    json.dump(
        {
            "cell": bank,
            "family": fam,
            "family_positions_self": fam_pos,
            "remaining": [r["position"] for r in rest],
            "votes": votes,
            "vote_counts": {str(k): v for k, v in cnt.items()},
            "widen_majority": widen,
        },
        open(f"{a.out}/{bank}_Wself.json", "w"),
        indent=1,
    )
    print(bank, "self-family", fam_pos, "-> widen (majority)", widen, flush=True)
