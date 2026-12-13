#!/usr/bin/env python3
"""Rebuild the frozen MathConstruct 60/60 split files from the shipped problem ids.

The split files are not distributed with this repository.
data/processed/mathconstruct/split_ids.json lists, for each split, the problem ids with their split
metadata and the sha256 of the frozen file. This script takes the problem text from the upstream
package (eth-sri/mathconstruct, commit 3e51d847547a6586237ae55b83131b0e31b8476d, cloned to
mathconstruct_core/vendor/mathconstruct):

    problem = get_problem() + "\\n\\n" + get_formatting_instructions()

writes the two jsonl files, and fails if a file does not match its recorded sha256.

Run it with the grader's Python 3.12 environment (the one that can import math_construct):
    <grader python> mathconstruct_core/build_split_from_ids.py
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor", "mathconstruct", "src"))
OUT_DIR = os.path.join(os.path.dirname(HERE), "data", "processed", "mathconstruct")


def main():
    from math_construct.problems import get_all_problem_classes

    classes = {c.config.name: c for c in get_all_problem_classes()}
    spec = json.load(open(os.path.join(OUT_DIR, "split_ids.json"), encoding="utf-8"))
    for split in ("train", "eval"):
        rows = []
        for r in spec[split]["rows"]:
            inst = classes[r["id"]].get_original()
            fmt = inst.get_formatting_instructions() or ""
            rows.append(dict(r, problem=inst.get_problem() + "\n\n" + fmt))
        rows.sort(key=lambda r: r["id"])
        data = "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows
        ).encode("utf-8")
        got = hashlib.sha256(data).hexdigest()
        if got != spec[split]["sha256"]:
            raise SystemExit(
                f"{split}: sha256 {got} != expected {spec[split]['sha256']} "
                "(check the upstream commit of mathconstruct_core/vendor/mathconstruct)"
            )
        path = os.path.join(OUT_DIR, spec[split]["file"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        print(f"{split}: wrote {len(rows)} rows to {path} (sha256 ok)")


if __name__ == "__main__":
    main()
