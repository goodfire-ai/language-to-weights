#!/usr/bin/env python3
"""Pool two independent avg@8 evaluations of the same weights and prompt into avg@16.

Evaluation A = <NAME>.jsonl.summary.json, evaluation B = <NAME>_b.jsonl.summary.json (both
written by eval_tinker.py, in $L2W_EVALS_DIR, default evals/). Both list per_problem rows
[problem_id, n_correct, n].
avg16 = mean over problems of (cA+cB)/(nA+nB); SE = sd(per-problem acc)/sqrt(P).
Writes <NAME>_avg16.summary.json next to them and prints one table (also avg16_<date>.md
there with --md).
"""

import argparse
import datetime as dt
import glob
import json
import math
import os
import pathlib
import statistics

EVD = pathlib.Path(os.environ.get("L2W_EVALS_DIR", "evals"))


def pool(name):
    a = json.load(open(EVD / f"{name}.jsonl.summary.json"))
    b = json.load(open(EVD / f"{name}_b.jsonl.summary.json"))
    assert (
        a["task"] == b["task"]
        and a.get("model_path") == b.get("model_path")
        and a.get("lesson_block_sha256") == b.get("lesson_block_sha256")
    ), name
    A = {r[0]: (r[1], r[2]) for r in a["per_problem"]}
    B = {r[0]: (r[1], r[2]) for r in b["per_problem"]}
    common = sorted(set(A) & set(B))
    accs = [(A[p][0] + B[p][0]) / (A[p][1] + B[p][1]) for p in common]
    m = sum(accs) / len(accs)
    se = (statistics.pstdev(accs) / math.sqrt(len(accs))) if len(accs) > 1 else 0.0
    out = {
        "name": name,
        "task": a["task"],
        "model_path": a.get("model_path"),
        "prompt_variant": a.get("prompt_variant"),
        "lesson_block_sha256": a.get("lesson_block_sha256"),
        "problems": len(common),
        "samples": sum(A[p][1] + B[p][1] for p in common),
        "avg16": round(m, 4),
        "se": round(se, 4),
        "read_a": a["avg_acc"],
        "read_b": b["avg_acc"],
        "ab_diff_pp": round(100 * (b["avg_acc"] - a["avg_acc"]), 1),
        "finished_frac": round((a["finished_frac"] + b["finished_frac"]) / 2, 4),
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (EVD / f"{name}_avg16.summary.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--md", action="store_true")
    a = ap.parse_args()
    names = a.names or sorted(
        os.path.basename(p)[: -len("_b.jsonl.summary.json")]
        for p in glob.glob(str(EVD / "*_b.jsonl.summary.json"))
    )
    rows = [pool(n) for n in names if (EVD / f"{n}.jsonl.summary.json").exists()]
    lines = [
        "| cell | task | eval A | eval B | B−A pp | avg@16 | ±SE | fin% |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['name']} | {r['task']} | {r['read_a']:.3f} | {r['read_b']:.3f} | {r['ab_diff_pp']:+.1f} | **{r['avg16']:.3f}** | {r['se']:.3f} | {100 * r['finished_frac']:.0f} |"
        for r in rows
    ]
    print("\n".join(lines))
    if a.md:
        p = EVD / f"avg16_{dt.datetime.now(dt.timezone.utc):%Y-%m-%d}.md"
        p.write_text("\n".join(lines) + "\n")
        print("wrote", p)
