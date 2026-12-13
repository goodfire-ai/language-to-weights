#!/usr/bin/env python3
"""Freeze the 100/100/284 split (seed 7; stratified by each task's LEAST-COMMON GSL family,
largest-remainder quotas) and verify that the four files reproduce our sha256s
(data/EXPECTED_SHA256.json). Byte-identical reproduction of the published split."""

from __future__ import annotations
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

SEED = 7
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CLEAN = DATA_DIR / "crosspl_ffi_clean.jsonl"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    rows = [json.loads(l) for l in open(CLEAN) if l.strip()]
    assert len(rows) == 484
    fam_count = Counter(f for r in rows for f in r["gsl_families"])

    def primary_family(r):
        fams = r["gsl_families"] or ["_none"]
        return min(fams, key=lambda f: (fam_count[f], f))

    groups = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        groups[primary_family(r)].append(r)
    rng = random.Random(SEED)
    for g in groups.values():
        rng.shuffle(g)

    def quotas(total):
        raw = {f: total * len(g) / 484 for f, g in groups.items()}
        base = {f: int(v) for f, v in raw.items()}
        short = total - sum(base.values())
        for f in sorted(raw, key=lambda f: raw[f] - base[f], reverse=True)[:short]:
            base[f] += 1
        return base

    q_train, q_eval = quotas(100), quotas(100)
    train, eval_, spare = [], [], []
    for f in sorted(groups):
        g = groups[f]
        t, e = q_train.get(f, 0), q_eval.get(f, 0)
        if t + e > len(g):
            e = max(0, len(g) - t)
        train += g[:t]
        eval_ += g[t : t + e]
        spare += g[t + e :]
    rng.shuffle(spare)
    while len(train) < 100:
        train.append(spare.pop())
    while len(eval_) < 100:
        eval_.append(spare.pop())
    assert (
        len(train) == 100
        and len(eval_) == 100
        and len(spare) == 284
        and not ({r["id"] for r in train} & {r["id"] for r in eval_})
    )
    for sub in (train, eval_, spare):
        sub.sort(key=lambda r: r["id"])

    def write(name, subset):
        p = DATA_DIR / name
        with open(p, "w") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return p

    paths = {
        "crosspl_ffi_clean.jsonl": CLEAN,
        "crosspl_train.jsonl": write("crosspl_train.jsonl", train),
        "crosspl_eval.jsonl": write("crosspl_eval.jsonl", eval_),
        "crosspl_spare.jsonl": write("crosspl_spare.jsonl", spare),
    }
    got = {k: sha256(p) for k, p in paths.items()}
    exp = json.load(open(DATA_DIR / "EXPECTED_SHA256.json"))
    ok = all(got[k] == exp[k] for k in exp)
    json.dump(
        {
            "seed": SEED,
            "sizes": {"train": 100, "eval": 100, "spare": 284},
            "sha256": got,
            "matches_published": ok,
        },
        open(DATA_DIR / "split_manifest.json", "w"),
        indent=2,
    )
    print(f"split written; sha256 match with the published split: {ok}")
    if not ok:
        for k in exp:
            print(f"  {k}: expected {exp[k][:16]}… got {got[k][:16]}…")
        sys.exit(1)


if __name__ == "__main__":
    main()
