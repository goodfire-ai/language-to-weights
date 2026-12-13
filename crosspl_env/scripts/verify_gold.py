#!/usr/bin/env python3
"""Gate: every clean-set gold solution must pass BOTH graders (484/484), and a no-op candidate must
pass NONE (--noop-audit). Grades gold exactly like a model candidate: solution half as candidate +
hidden test half."""

from __future__ import annotations
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosspl_env import grade_v1, grade_v2, load_clean_set


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--noop-audit", action="store_true")
    args = ap.parse_args()
    tasks = load_clean_set()
    assert len(tasks) == 484
    if args.noop_audit:
        noop = "import ctypes\nimport os\n"
        with ThreadPoolExecutor(args.jobs) as ex:
            vac = [
                tid
                for tid, ok in ex.map(
                    lambda t: (
                        t.id,
                        grade_v1(noop, t.assert_test, timeout_s=args.timeout)["passed"],
                    ),
                    tasks,
                )
                if ok
            ]
        print(f"NOOP-AUDIT: {len(vac)} vacuous of {len(tasks)} (must be 0): {sorted(vac)}")
        sys.exit(1 if vac else 0)

    def one(t):
        sol = t.canonical_solution[: t.canonical_solution.find("def assert_test")].rstrip() + "\n"
        return (
            t.id,
            grade_v1(sol, t.assert_test, timeout_s=args.timeout),
            grade_v2(sol, t.assert_test, timeout_s=args.timeout),
        )

    fails = []
    with ThreadPoolExecutor(args.jobs) as ex:
        for tid, r1, r2 in ex.map(one, tasks):
            if not (r1["passed"] and r2["passed"]):
                fails.append((tid, r1, r2))
    print(
        f"GOLD: v1 {len(tasks) - sum(1 for f in fails if not f[1]['passed'])}/{len(tasks)}  v2 {len(tasks) - sum(1 for f in fails if not f[2]['passed'])}/{len(tasks)}"
    )
    for tid, r1, r2 in fails[:10]:
        print(
            f"  FAIL id={tid} v1={r1['passed']} v2={r2['passed']} rc={r1.get('rc')} timeout={r1.get('timeout')}\n    {(r1.get('stderr') or '')[-300:]}"
        )
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
