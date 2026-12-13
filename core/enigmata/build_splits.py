#!/usr/bin/env python3
"""Freeze 100-train / 100-eval splits of Enigmata subtasks.

Source: Hugging Face dataset BytedTsinghua-SIA/Enigmata-Data at revision
95f6920c2428c762ba6a6a2038af7dbe15eb7c75, hard tier only. The dataset directory
is read from the environment variable L2W_ENIGMATA_DATA (default:
enigmata/vendor/Enigmata-Data, relative to the working directory).

The seven subtasks below are sampled in order from one seeded generator. The
paper uses big_bench_symbolic.

Differences from upstream:
  - hamiltonian_path / hamiltonian_cycle: YES-instances only (the upstream
    verifier does not credit the "NO" answer).
  - stack_permutation keeps both classes (valid 60% / invalid 40% in the
    hard pool).

Usage: python enigmata/build_splits.py --out data/processed/enigmata
"""

import argparse
import hashlib
import json
import os
import random

DATA = os.environ.get("L2W_ENIGMATA_DATA", os.path.join("enigmata", "vendor", "Enigmata-Data"))
TASKS = [
    "hamiltonian_path",
    "hamiltonian_cycle",
    "car_painting",
    "knights_and_knaves",
    "stack_permutation",
    "hitori",
    "big_bench_symbolic",
]
SEED = 7
N_TRAIN, N_EVAL = 100, 100


def meta_of(r):
    m = r["meta"]
    return json.loads(m) if isinstance(m, str) else m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = random.Random(SEED)
    manifest = {"seed": SEED, "source": DATA, "tier": "hard", "tasks": {}}
    for t in TASKS:
        rows = [json.loads(l) for l in open(f"{DATA}/{t}/en/train.jsonl")]
        pool = [r for r in rows if meta_of(r).get("difficulty_level") == "hard"]
        if t in ("hamiltonian_path", "hamiltonian_cycle"):  # YES-instances only
            pool = [r for r in pool if str(r["answer"]).strip() != "NO"]
        # dedup by id, then by prompt hash
        seen_id, seen_ph, dedup = set(), set(), []
        for r in pool:
            rid = meta_of(r).get("id")
            ph = hashlib.sha256(r["prompt"].encode()).hexdigest()
            if rid in seen_id or ph in seen_ph:
                continue
            seen_id.add(rid)
            seen_ph.add(ph)
            dedup.append(r)
        assert len(dedup) >= N_TRAIN + N_EVAL, f"{t}: only {len(dedup)} unique rows"
        picks = rng.sample(dedup, N_TRAIN + N_EVAL)
        splits = {"train": picks[:N_TRAIN], "eval": picks[N_TRAIN:]}
        os.makedirs(f"{args.out}/{t}", exist_ok=True)
        info = {"pool_hard": len(pool), "pool_unique": len(dedup)}
        for name, rs in splits.items():
            path = f"{args.out}/{t}/{name}.jsonl"
            with open(path, "w") as f:
                for r in rs:
                    f.write(
                        json.dumps(
                            {
                                "task_name": t,
                                "prompt": r["prompt"],
                                "answer": r["answer"],
                                "meta": r["meta"],
                            }
                        )
                        + "\n"
                    )
            info[name] = {
                "n": len(rs),
                "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
            }
            if t == "stack_permutation":
                inv = sum(1 for r in rs if "not a valid" in str(r["answer"]))
                info[name]["invalid_share"] = inv / len(rs)
        manifest["tasks"][t] = info
        print(t, json.dumps(info)[:220])
    with open(f"{args.out}/MANIFEST.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print("MANIFEST written.")


if __name__ == "__main__":
    main()
