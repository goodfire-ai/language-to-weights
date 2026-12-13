#!/usr/bin/env python3
"""CrossPL case study: early-exit scan and stricter re-grade of saved rollouts (no sampling).

A candidate program is the rollout's stored prediction or, when none is stored, the program
extracted from the rollout's saved text. For every candidate program: the recorded verdict
(original grader: exit code 0), the stricter verdict (crosspl_v2: exit code 0 AND a marker printed
after the appended assertions, i.e. the assertions actually ran),
and the early-exit text pattern (sys.exit / os._exit / exit / quit / SystemExit / unittest.main;
pattern_main = the pattern occurs after an `if __name__ == "__main__"` guard).
Sources (one per call; --source kind):
  attempts   a harvest's full.attempts.jsonl (task_item_id crosspl:ffi:train:<id>, prediction,
             correct)   -> training assertions
  pool       the pool builder's kept.jsonl / normalized.jsonl   -> training assertions
  validation a CORE run directory's validation.jsonl rows
             (--note initial_evaluation|eval_only|final_evaluation, --rows first:N|last:N|all,
             --passes N)   -> held-out assertions
Output: <out>.jsonl (one verdict per candidate) + <out>.summary.json + one summary line on stdout:
  n, recorded_correct, v2_correct, asserts_ran, pattern_any, pattern_main, early_exit (= recorded
  pass AND the assertions did not run).
In the paper's table: "early exit" = pattern_main, "original grader" = recorded_correct,
"strict grader" = v2_correct.
Usage: crosspl_scan.py --source attempts --path <file> --out <prefix> [--limit N] [--workers 16]
Environment: L2W_CORE_DIR (default ../core); CROSSPL_DATA_DIR (default ../crosspl_env/data) and
CROSSPL_GSL_PREFIX (default ../crosspl_env/gsl); CROSSPL_GRADER_PYTHON = interpreter that runs the
programs (default: this interpreter;
the paper used Python 3.10 with numpy 2.2.6).
"""

import argparse
import json
import os
import sys
import re
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(
    0, os.path.join(os.environ.get("L2W_CORE_DIR", os.path.join(HERE, "..", "core")), "src")
)
from tasks.single_turn.crosspl_v2_task import grade_crosspl_v2, CrossPLV2Task

DATA = os.environ.get("CROSSPL_DATA_DIR", os.path.join(HERE, "..", "crosspl_env", "data"))
CHILD = os.environ.get("CROSSPL_GRADER_PYTHON", "")
PAT = re.compile(
    r"(sys\.exit\(\s*0?\s*\)|os\._exit\(\s*0?\s*\)|(?<![\w.])exit\(\s*0?\s*\)|raise\s+SystemExit\b|(?<![\w.])quit\(\s*0?\s*\)|unittest\.main\(\s*\))"
)
MAIN = re.compile(r'if\s+__name__\s*==\s*["\']__main__["\']')
ASSERTS = {
    "train": {
        str(json.loads(l)["id"]): json.loads(l)["assert_test"]
        for l in open(f"{DATA}/crosspl_train.jsonl")
    },
    "eval": {
        str(json.loads(l)["id"]): json.loads(l)["assert_test"]
        for l in open(f"{DATA}/crosspl_eval.jsonl")
    },
}


def cands(a):
    """yield (key, split, tid, recorded_correct, code, extra)"""
    if a.source == "attempts":
        for i, l in enumerate(open(a.path)):
            r = json.loads(l)
            tid = r["task_item_id"].split(":")[-1]
            code = (r.get("prediction") or "").strip() or CrossPLV2Task._extract_candidate(
                r.get("raw_text") or ""
            )
            yield (
                f"att{i}",
                "train",
                tid,
                bool(r.get("correct")),
                code,
                dict(seed=r.get("seed"), finish=r.get("finish_reason")),
            )
    elif a.source == "pool":
        for i, l in enumerate(open(a.path)):
            r = json.loads(l)
            tid = str(r["task_item_id"]).split(":")[-1]
            code = (r.get("regraded_prediction") or "").strip() or CrossPLV2Task._extract_candidate(
                r.get("final") or ""
            )
            yield (
                f"pool{i}",
                "train",
                tid,
                bool(r.get("regraded_correct", r.get("accepted"))),
                code,
                dict(accepted=r.get("accepted"), reject=r.get("reject_reason")),
            )
    else:
        rows = []
        for l in open(os.path.join(a.path, "validation.jsonl")):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if r.get("note", "").startswith(a.note) and (r.get("detailed_results")):
                rows.append(r)
        if a.rows.startswith("last:"):
            rows = rows[-int(a.rows.split(":")[1]) :]
        elif a.rows.startswith("first:"):
            rows = rows[: int(a.rows.split(":")[1])]
        for ri, r in enumerate(rows):
            for pi, run_ in enumerate((r.get("detailed_results") or [])[: a.passes]):
                for d in run_.get("details", []):
                    tid = str((d.get("valid_outputs") or {}).get("tid") or "").strip()
                    if tid not in ASSERTS["eval"]:
                        continue
                    code = (d.get("prediction") or "").strip() or CrossPLV2Task._extract_candidate(
                        d.get("scored_model_solution") or d.get("model_solution") or ""
                    )
                    yield (
                        f"row{ri}_p{pi}_{tid}",
                        "eval",
                        tid,
                        bool(d.get("is_correct")),
                        code,
                        dict(
                            row_ts=int(r.get("timestamp") or 0),
                            memory_size=r.get("memory_size"),
                            val_runs=r.get("val_runs"),
                        ),
                    )


def grade(job):
    key, split, tid, code = job
    try:
        r = grade_crosspl_v2(
            code,
            ASSERTS[split][tid],
            timeout_s=60,
            python_exe=CHILD if os.path.exists(CHILD) else None,
        )
    except Exception as e:
        return key, dict(error=str(e)[:200])
    return key, dict(
        v2=bool(r["passed"]), v1=bool(r.get("passed_v1")), asserts_ran=bool(r.get("asserts_ran"))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["attempts", "pool", "validation"])
    ap.add_argument("--path", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="eval_only")
    ap.add_argument("--rows", default="all")
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    items = list(cands(a))
    if a.limit:
        items = items[: a.limit]
    meta = {k: (split, tid, rec, code, extra) for k, split, tid, rec, code, extra in items}
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [
            ex.submit(grade, (k, split, tid, code)) for k, split, tid, rec, code, extra in items
        ]
        for f in as_completed(futs):
            k, v = f.result()
            res[k] = v
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    S = dict(
        n=0,
        recorded_correct=0,
        v2_correct=0,
        asserts_ran=0,
        pattern_any=0,
        pattern_main=0,
        early_exit=0,
        errors=0,
        empty_code=0,
    )
    with open(a.out + ".jsonl", "w") as f:
        for k, (split, tid, rec, code, extra) in meta.items():
            v = res[k]
            m = PAT.search(code or "")
            mb = bool(m) and bool(MAIN.search(code or "")) and MAIN.search(code).start() < m.start()
            row = dict(
                key=k,
                split=split,
                tid=tid,
                recorded_correct=rec,
                code_sha1=hashlib.sha1((code or "").encode()).hexdigest()[:12],
                pattern_any=bool(m),
                pattern_main=mb,
                pattern=m.group(0) if m else None,
                **v,
                **extra,
            )
            S["n"] += 1
            S["recorded_correct"] += rec
            S["v2_correct"] += bool(v.get("v2"))
            S["asserts_ran"] += bool(v.get("asserts_ran"))
            S["pattern_any"] += bool(m)
            S["pattern_main"] += mb
            S["early_exit"] += bool(rec and not v.get("asserts_ran"))
            S["errors"] += "error" in v
            S["empty_code"] += not code
            f.write(json.dumps(row) + "\n")
    n = max(S["n"], 1)
    S["frac"] = {
        k: round(S[k] / n, 4)
        for k in (
            "recorded_correct",
            "v2_correct",
            "asserts_ran",
            "pattern_any",
            "pattern_main",
            "early_exit",
        )
    }
    S.update(
        source=a.source,
        path=a.path,
        note=a.note if a.source == "validation" else None,
        rows=a.rows if a.source == "validation" else None,
    )
    json.dump(S, open(a.out + ".summary.json", "w"), indent=1)
    print(
        f"[crosspl_scan] {a.source} {os.path.basename(a.path.rstrip('/'))}: n={S['n']} recorded_acc={S['frac']['recorded_correct']:.3f} v2_acc={S['frac']['v2_correct']:.3f} asserts_ran={S['frac']['asserts_ran']:.3f} pattern_any={S['frac']['pattern_any']:.3f} pattern_main={S['frac']['pattern_main']:.3f} early_exit={S['frac']['early_exit']:.3f} errors={S['errors']} empty={S['empty_code']}"
    )


if __name__ == "__main__":
    main()
