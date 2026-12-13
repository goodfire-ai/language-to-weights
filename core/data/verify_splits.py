#!/usr/bin/env python3
"""Check the task data files against data/SPLITS.json (row counts and sha256).

Usage: python data/verify_splits.py
Files marked "included": false are not distributed with this repository; see data/README.md for how
to rebuild them. A missing file is reported and makes the script exit non-zero.
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    spec = json.load(open(os.path.join(HERE, "SPLITS.json")))
    bad = 0
    for rel, info in spec.items():
        path = os.path.join(HERE, rel)
        # same variable as the task code
        if info["task"].startswith("crosspl") and os.environ.get("CROSSPL_DATA_DIR"):
            path = os.path.join(os.environ["CROSSPL_DATA_DIR"], os.path.basename(rel))
        if not os.path.exists(path):
            print(
                f"MISSING  {rel}"
                + (
                    ""
                    if info["included"]
                    else "  (not distributed; rebuild it, see data/README.md)"
                )
            )
            bad += 1
            continue
        raw = open(path, "rb").read()
        ok = hashlib.sha256(raw).hexdigest() == info["sha256"]
        if ok and info["n"] is not None:
            ok = sum(1 for line in raw.split(b"\n") if line.strip()) == info["n"]
        print(f"{'OK      ' if ok else 'MISMATCH'} {rel}")
        bad += 0 if ok else 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
