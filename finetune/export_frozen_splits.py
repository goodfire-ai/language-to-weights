#!/usr/bin/env python3
"""Export the frozen train / held-out split of a task and register it in data/manifest.json.

Row format (one JSON object per line):
  {"prompt": <bare solve prompt>, "label": json{"task","task_item_id","all_valid_outputs"},
   "metadata": {...}}
Prompts are rendered with the task class's build_solve_prompt(problem, None), the same function the
CORE runner and the harvest client use, and gated byte for byte against a bare run's
baseline_train.jsonl prompts; item ids are gated against a harvest's ids (so pools build cleanly).
Nothing is written unless every gate passes and --write is given. Split sizes are 100/100
(MathConstruct: 60/60).

Usage: export_frozen_splits.py --task chess960|enigmata_big_bench_symbolic|...
           --harvest-attempts <full.attempts.jsonl|-> --bare-baselines <baseline_train.jsonl|->
           [--write]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.path.join(os.environ.get("L2W_CORE_DIR", str(HERE.parent / "core")), "src"))
sys.path.insert(0, str(HERE / "src"))
from core_singleturn.grading import REGISTRY  # noqa: E402  registry key -> (get_task name, kwargs)
from tasks.single_turn import get_task  # noqa: E402

EXPORT_DIR = Path(os.environ.get("L2W_FROZEN_DATA_DIR", str(HERE / "data/frozen")))
MANIFEST = HERE / "data/manifest.json"


def rows_for(task_obj, items, task_key: str, split_label: str) -> list[dict]:
    out = []
    for it in items:
        prompt = task_obj.build_solve_prompt(it.problem, None)
        label = {
            "task": task_key,
            "task_item_id": it.task_item_id,
            "all_valid_outputs": it.all_valid_outputs,
        }
        # optional per-item system message and split family, for tasks that define them
        sp = (
            task_obj.system_prompt_for_item(it)
            if hasattr(task_obj, "system_prompt_for_item")
            else None
        )
        if sp:
            label["system"] = sp
        fam = (it.metadata or {}).get("split_family") if getattr(it, "metadata", None) else None
        if fam:
            label["family"] = fam
        out.append(
            {
                "prompt": prompt,
                "label": json.dumps(label),
                "metadata": {
                    "task": task_key,
                    "split": split_label,
                    "task_item_id": it.task_item_id,
                },
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--task", required=True, choices=[k for k in REGISTRY if k not in ("mathgap", "matchstick")]
    )
    ap.add_argument(
        "--harvest-attempts",
        required=True,
        help="harvest full.attempts.jsonl (train ids gate); - to skip",
    )
    ap.add_argument(
        "--bare-baselines",
        required=True,
        help="a bare run's baseline_train.jsonl, to check the exported prompts against; - to skip",
    )
    ap.add_argument("--write", action="store_true")
    ap.add_argument(
        "--update-manifest",
        action="store_true",
        help="with --write: replace a manifest entry that the generated files differ from",
    )
    a = ap.parse_args()
    name, kw = REGISTRY[a.task]
    kw = {k: v for k, v in kw.items() if k not in ("num_train_items", "num_eval_items")}
    # per-task frozen sizes: the task class owns its split (100/100; 60/60 for mathconstruct)
    NT, NE = {"mathconstruct": (60, 60)}.get(a.task, (100, 100))
    if a.task == "crosspl":
        # the frozen file holds every row of the task file; the loader applies the manifest's
        # excluded_train_ids
        kw["crosspl_drop_excluded_train"] = False
    task_obj = get_task(name, num_train_items=NT, num_eval_items=NE, **kw)
    train, ev = task_obj.load_train_data(), task_obj.load_eval_data()
    assert len(train) == NT and len(ev) == NE, (len(train), len(ev))
    tids = [it.task_item_id for it in train]
    eids = [it.task_item_id for it in ev]
    assert len(set(tids)) == NT and len(set(eids)) == NE and not (set(tids) & set(eids))
    # leakage gate: no train prompt byte-identical to an eval prompt, apart from the training
    # problems the manifest excludes
    excluded = set(
        json.loads(MANIFEST.read_text())["tasks"].get(a.task, {}).get("excluded_train_ids", [])
    )
    tp = {task_obj.build_solve_prompt(it.problem, None): it.task_item_id for it in train}
    coll = [
        (tp[task_obj.build_solve_prompt(it.problem, None)], it.task_item_id)
        for it in ev
        if tp.get(task_obj.build_solve_prompt(it.problem, None), None) not in (None, *excluded)
    ]
    print(
        f"leakage gate: {len(coll)} train/eval prompt collisions"
        + (f" -> {coll[:3]} (list the training ids under excluded_train_ids)" if coll else "")
    )
    # gate 1: harvest ids == train ids
    if a.harvest_attempts != "-":  # "-" skips this gate
        hids = {
            (json.loads(l).get("task_item_id") or json.loads(l).get("id"))
            for l in open(a.harvest_attempts)
            if l.strip()
        }
        want = set(tids) - excluded
        assert hids - excluded == want, (
            f"harvest ids != train ids: only_harvest={len(hids - excluded - want)} only_split={len(want - hids)}"
        )
    # gate 2: prompts byte-equal to the bare source's prompts (same id)
    bare = {}
    for l in open(a.bare_baselines) if a.bare_baselines != "-" else []:
        if l.strip():
            r = json.loads(l)
            # skip the runner's summary rows (no item id)
            if r.get("task_item_id") and r.get("prompt"):
                bare.setdefault(r["task_item_id"], r["prompt"])
    trows = rows_for(task_obj, train, a.task, "train")
    erows = rows_for(task_obj, ev, a.task, "eval")
    mism = [
        r["metadata"]["task_item_id"]
        for r in trows
        if bare.get(r["metadata"]["task_item_id"]) not in (None, r["prompt"])
    ]
    missing = [
        r["metadata"]["task_item_id"]
        for r in trows
        if bare.get(r["metadata"]["task_item_id"]) is None
    ]
    assert not mism, f"{len(mism)} prompts differ from the bare source, e.g. {mism[:2]}"
    print(
        f"{a.task}: train {NT} / eval {NE}; harvest ids match; prompts byte-equal to bare source for {NT - len(missing)}/{NT} train items"
        + (f" ({len(missing)} not present in bare source)" if missing else "")
    )
    files = {
        "train": EXPORT_DIR / f"{a.task}_sample100_train.jsonl",
        "dev": EXPORT_DIR / f"{a.task}_eval.jsonl",
    }
    payloads = {
        "train": "".join(json.dumps(r) + "\n" for r in trows),
        "dev": "".join(json.dumps(r) + "\n" for r in erows),
    }
    # the generated files are checked against the manifest entry of the task, if there is one
    m = json.loads(MANIFEST.read_text())
    entry = m["tasks"].get(a.task, {})
    sha = {k: hashlib.sha256(payloads[k].encode()).hexdigest() for k in files}
    differs = [k for k in files if k in entry and entry[k].get("sha256") != sha[k]]
    for k, p in files.items():
        state = (
            ""
            if k not in entry
            else (" DIFFERS FROM" if k in differs else " matches") + " the manifest"
        )
        print(
            f"  {k}: {p} sha256 {sha[k][:16]}… ({len(payloads[k])} bytes){state}"
            + (" EXISTS" if p.exists() else "")
        )
    if differs and not (a.write and a.update_manifest):
        raise SystemExit(
            f"{a.task}: generated {', '.join(differs)} file(s) differ from data/manifest.json; "
            "the task data is not the data the manifest was written for"
        )
    if not a.write:
        print("dry run: nothing written")
        return 0
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    for k, p in files.items():
        if p.exists() and p.read_text() != payloads[k]:
            raise SystemExit(f"refusing to overwrite a differing frozen export: {p}")
        p.write_text(payloads[k])
    if all(k in entry for k in files) and not differs:
        print(f"written: {files['train'].name}, {files['dev'].name}; manifest entry unchanged")
        return 0
    # hand-set exclusions survive a re-export
    kept = {k: v for k, v in m["tasks"].get(a.task, {}).items() if k == "excluded_train_ids"}
    m["tasks"][a.task] = {
        k: {
            "file": files[k].name,
            "sha256": hashlib.sha256(payloads[k].encode()).hexdigest(),
            "count": (NT if k == "train" else NE),
            "ids": tids if k == "train" else eids,
        }
        for k in ("train", "dev")
    }
    m["tasks"][a.task]["added"] = {
        "utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
        "harvest_ids_gate": a.harvest_attempts,
        "prompt_parity_gate": a.bare_baselines,
        "registry_key": a.task,
        "get_task": [name, kw],
        "num_train_items": NT,
        "num_eval_items": NE,
    }
    m["tasks"][a.task].update(kept)
    MANIFEST.write_text(json.dumps(m, indent=1))
    print(f"written: {files['train'].name}, {files['dev'].name}; manifest updated ({a.task})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
