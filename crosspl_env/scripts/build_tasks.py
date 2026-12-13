#!/usr/bin/env python3
"""Build the 484-task clean set from the vendored upstream repo (deterministic). Excludes 15 BROKEN
ids (the gold solution fails, or the harness fails on ordering) and
23 VACUOUS ids (a no-op candidate `import ctypes` passes their tests, i.e. the tests never exercise
the candidate; found by scripts/verify_gold.py --noop-audit)."""

from __future__ import annotations
import argparse
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "vendor" / "crosspl" / "PolyBench" / "FFI_Bench"
OUT_DEFAULT = ROOT / "data" / "crosspl_ffi_clean.jsonl"
BROKEN_IDS = {19, 97, 119, 258, 298, 413, 416, 417, 439, 41, 73, 145, 154, 306, 448}
VACUOUS_IDS = {
    93,
    99,
    102,
    117,
    122,
    144,
    267,
    304,
    318,
    327,
    332,
    373,
    382,
    386,
    389,
    395,
    405,
    419,
    438,
    474,
    477,
    510,
    522,
}
GSL_FN_RE = re.compile(r"\bgsl_[A-Za-z0-9_]+\b")
_TWO_TOKEN = {
    "histogram2d",
    "matrix",
    "vector",
    "rng",
    "ran",
    "cdf",
    "sf",
    "blas",
    "linalg",
    "eigen",
    "fft",
    "integration",
    "interp",
    "spline",
    "odeiv2",
    "root",
    "min",
    "multifit",
    "multimin",
    "multiroot",
    "stats",
    "sort",
    "permutation",
    "combination",
    "complex",
    "poly",
    "cheb",
    "sum",
    "siman",
    "ntuple",
    "monte",
    "wavelet",
    "dht",
    "deriv",
    "fit",
    "bspline",
    "spmatrix",
    "spblas",
    "splinalg",
    "rstat",
    "filter",
    "movstat",
}


def gsl_family(fn: str) -> str:
    parts = fn.split("_")
    if len(parts) >= 2 and parts[1] in _TWO_TOKEN:
        return f"gsl_{parts[1]}"
    return f"gsl_{parts[1]}" if len(parts) >= 2 else fn


def split_canonical(canonical: str, tid: int):
    idx = canonical.find("def assert_test")
    if idx < 0:
        raise ValueError(f"task {tid}: no `def assert_test` in Canonical_solution")
    return canonical[:idx].rstrip() + "\n", canonical[idx:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    args = ap.parse_args()
    files = sorted(BENCH_DIR.glob("FFI_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    assert len(files) == 522, (
        f"expected 522 upstream FFI tasks, found {len(files)} (run scripts/fetch_upstream.sh)"
    )
    rows, fam_counter = [], Counter()
    for f in files:
        d = json.loads(f.read_text())
        tid = int(d["Task_id"])
        assert f.stem == f"FFI_{tid}"
        if tid in BROKEN_IDS or tid in VACUOUS_IDS:
            continue
        instr, canonical = d["Instruction"], d["Canonical_solution"]
        assert "/usr/local/gsl/lib" in instr, f"task {tid}: no GSL path in Instruction"
        solution_part, assert_part = split_canonical(canonical, tid)
        assert "assert_test()" in assert_part, f"task {tid}: assert_test never called"
        fns = sorted(set(GSL_FN_RE.findall(solution_part)))
        fams = sorted({gsl_family(fn) for fn in fns})
        fam_counter.update(fams)
        rows.append(
            {
                "id": tid,
                "problem": instr,
                "assert_test": assert_part,
                "canonical_solution": canonical,
                "gsl_functions": fns,
                "gsl_families": fams,
            }
        )
    assert len(rows) == 484, f"clean set must be 484 tasks, got {len(rows)}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as out:
        for r in rows:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} tasks -> {args.out}; {len(fam_counter)} GSL families")


if __name__ == "__main__":
    main()
