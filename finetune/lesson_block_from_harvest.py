#!/usr/bin/env python3
"""Render the insight block a harvest showed the model (one global top-25 list).

The harvest records carry one ordered list of lesson ids (the frozen bank's top-25 under the
retrieval rule, neighbourhood = the whole training split). This writes those lesson texts as the
runner's numbered block (format_lesson_block), for evaluations with the bank in the prompt
(eval_tinker.py --lesson-block-file).

With --allow-majority, records that list the same ids in more than one order are accepted and the
most frequent order is written.

Usage: lesson_block_from_harvest.py <harvest_dir> --out <block.txt> [--manifest <json>]
       [--allow-majority]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from l2w.tinker_env import format_lesson_block  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("harvest_dir", type=Path)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--manifest", type=Path, default=None)
ap.add_argument(
    "--allow-majority",
    action="store_true",
    help="if the records list the same lesson ids in more than one order, take the most frequent order and record every order in the manifest",
)
a = ap.parse_args()

lists = set()
for line in open(a.harvest_dir / "full.records.jsonl"):
    if line.strip():
        lists.add(tuple(json.loads(line)["lesson_ids"]))
_counts = {}
with open(a.harvest_dir / "full.records.jsonl") as _f:
    for _line in _f:
        _k = tuple(json.loads(_line)["lesson_ids"])
        _counts[_k] = _counts.get(_k, 0) + 1
_variants = None
if len(lists) != 1 and a.allow_majority and len({frozenset(k) for k in lists}) == 1:
    _ranked = sorted(_counts.items(), key=lambda kv: -kv[1])
    _maj = _ranked[0][0]
    _variants = [
        {
            "rows": n,
            "first_position_differing_from_majority": next(
                (q for q, (x, y) in enumerate(zip(_maj, k)) if x != y), None
            ),
        }
        for k, n in _ranked
    ]
    print(
        f"[allow-majority] {len(lists)} order variants of the same {len(_maj)} lesson ids; taking the most frequent ({_ranked[0][1]} rows)"
    )
    lists = {_maj}
if len(lists) != 1:
    raise SystemExit(
        f"expected exactly one ordered lesson list in the harvest records, found {len(lists)}"
    )
ordered = list(lists)[0]
ck_path = a.harvest_dir / "source_checkpoint.frozen.json"
ck = json.load(open(ck_path))
by_id = {l["lesson_id"]: l for l in ck["memory_lessons"]}
missing = [i for i in ordered if i not in by_id]
if missing:
    raise SystemExit(f"{len(missing)} lesson ids not in the frozen checkpoint")
texts = [by_id[i]["text"] for i in ordered]
block = format_lesson_block(texts)
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(block)
prov = json.load(open(a.harvest_dir / "PROVENANCE.json"))
manifest = {
    "harvest_dir": str(a.harvest_dir),
    "source_run": prov.get("source_run"),
    "checkpoint_sha256_recorded": prov.get("checkpoint_sha256"),
    "checkpoint_sha256_actual": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
    "bank_lessons": len(ck["memory_lessons"]),
    "displayed": len(ordered),
    "lesson_ids": list(ordered),
    "order_variants": _variants,
    "retrieval": prov.get("retrieval"),
    "block_sha256": hashlib.sha256(block.encode()).hexdigest(),
    "block_chars": len(block),
    "provenance_task_label": prov.get("task"),
}
(a.manifest or a.out.with_suffix(".manifest.json")).write_text(json.dumps(manifest, indent=1))
print(
    json.dumps(
        {k: manifest[k] for k in ("bank_lessons", "displayed", "block_sha256", "block_chars")}
    )
)
