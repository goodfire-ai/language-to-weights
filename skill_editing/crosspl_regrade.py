"""CrossPL: offline re-grade of saved held-out evaluations under the stricter grader
(crosspl_v2). No sampling. The program graded is the rollout's stored prediction or, when none is
stored, the program extracted from the rollout's saved text.

Sources:
  --runs-glob     CORE run directories' validation.jsonl files (bare evaluations: initial_evaluation
                  rows; in-context evaluations of a frozen bank: eval_only rows; CORE runs:
                  final_evaluation rows)
  --tinker-evals  optional directory with per-rollout files written by
                  ../finetune/eval_tinker.py (*cpl*.jsonl)
Output in --out: summary.tsv (per evaluation: rollouts, accuracy as recorded, accuracy under the
stricter grader, verdicts lost and gained), flips.jsonl (every rollout whose verdict changed) and
cache.jsonl (verdicts keyed by problem id and program hash, reused on the next call).
Environment: L2W_CORE_DIR (default ../core), CROSSPL_DATA_DIR, CROSSPL_GSL_PREFIX,
CROSSPL_GRADER_PYTHON (see crosspl_scan.py), WORKERS (default 16)."""

import argparse
import json
import glob
import os
import sys
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.environ.get("L2W_CORE_DIR", os.path.join(HERE, "..", "core"))
sys.path.insert(0, os.path.join(CORE, "src"))
from tasks.single_turn.crosspl_v2_task import grade_crosspl_v2, CrossPLV2Task

ap = argparse.ArgumentParser()
ap.add_argument(
    "--runs-glob",
    default=os.path.join(CORE, "runs", "crosspl", "*", "contrastive", "*", "validation.jsonl"),
    help="validation.jsonl files of CrossPL run directories",
)
ap.add_argument(
    "--tinker-evals",
    default=None,
    help="directory with per-rollout evaluation files of ../finetune/eval_tinker.py (optional)",
)
ap.add_argument("--out", required=True)
A = ap.parse_args()
OUT = A.out
RUNS_GLOB = A.runs_glob
TK = A.tinker_evals
CHILD = os.environ.get("CROSSPL_GRADER_PYTHON", "")
ASSERTS = {
    str(json.loads(l)["id"]): json.loads(l)["assert_test"]
    for l in open(
        os.path.join(
            os.environ.get("CROSSPL_DATA_DIR", os.path.join(HERE, "..", "crosspl_env", "data")),
            "crosspl_eval.jsonl",
        )
    )
}


def _grade(args):
    key, code, tid = args
    r = grade_crosspl_v2(
        code, ASSERTS[tid], timeout_s=60, python_exe=CHILD if os.path.exists(CHILD) else None
    )
    return key, bool(r["passed"]), bool(r.get("passed_v1")), bool(r.get("asserts_ran"))


def collect():
    """yield (source, evaluation_label, tid, recorded_correct, candidate_code)"""
    for vj in sorted(glob.glob(RUNS_GLOB)):
        run = vj.split("/contrastive/")[1].split("/")[0]
        for l in open(vj):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            note = r.get("note", "")
            if not (
                note.startswith("initial_evaluation")
                or note.startswith("eval_only")
                or note.startswith("final_evaluation")
            ):
                continue
            for ri, run_ in enumerate(r.get("detailed_results") or []):
                for d in run_.get("details", []):
                    tid = str((d.get("valid_outputs") or {}).get("tid") or "").strip()
                    if tid not in ASSERTS:
                        continue
                    code = (d.get("prediction") or "").strip() or CrossPLV2Task._extract_candidate(
                        d.get("scored_model_solution") or d.get("model_solution") or ""
                    )
                    yield (
                        "run",
                        f"{run}|{note}|ts{int(r.get('timestamp') or 0)}",
                        tid,
                        bool(d.get("is_correct")),
                        code,
                    )
    for tj in sorted(glob.glob(f"{TK}/*cpl*.jsonl")) if TK else []:
        if tj.endswith(".summary.json"):
            continue
        name = os.path.basename(tj)[:-6]
        for l in open(tj):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            tid = str(r.get("task_item_id", "")).split(":")[-1]
            if tid not in ASSERTS:
                continue
            code = (r.get("prediction") or "").strip() or CrossPLV2Task._extract_candidate(
                r.get("final") or ""
            )
            yield ("tinker", name, tid, bool(r.get("correct")), code)


def main():
    os.makedirs(OUT, exist_ok=True)
    cache = {}
    cp = f"{OUT}/cache.jsonl"
    if os.path.exists(cp):
        for l in open(cp):
            try:
                j = json.loads(l)
                cache[j["key"]] = (j["v2"], j["v1"], j["ran"])
            except Exception:
                pass
    items = list(collect())
    print("solutions:", len(items), flush=True)
    todo = {}
    for src, label, tid, rec, code in items:
        key = f"{tid}:{hashlib.sha1(code.encode('utf-8', 'replace')).hexdigest()}"
        if key not in cache and code.strip():
            todo[key] = (key, code, tid)
    print("to grade (unique):", len(todo), flush=True)
    with (
        open(cp, "a") as cf,
        ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "16"))) as ex,
    ):
        futs = [ex.submit(_grade, a) for a in todo.values()]
        done = 0
        t0 = time.time()
        for f in as_completed(futs):
            key, v2, v1, ran = f.result()
            cache[key] = (v2, v1, ran)
            cf.write(json.dumps({"key": key, "v2": v2, "v1": v1, "ran": ran}) + "\n")
            cf.flush()
            done += 1
            if done % 500 == 0:
                print(f"graded {done}/{len(futs)} in {time.time() - t0:.0f}s", flush=True)
    agg = {}
    flips = open(f"{OUT}/flips.jsonl", "w")
    for src, label, tid, rec, code in items:
        key = f"{tid}:{hashlib.sha1(code.encode('utf-8', 'replace')).hexdigest()}"
        v2, v1, ran = (
            cache.get(key, (False, False, False)) if code.strip() else (False, False, False)
        )
        a = agg.setdefault((src, label), [0, 0, 0, 0, 0])
        a[0] += 1
        a[1] += rec
        a[2] += v2
        a[3] += rec and not v2
        a[4] += (not rec) and v2
        if rec != v2:
            flips.write(
                json.dumps(
                    {
                        "src": src,
                        "evaluation": label,
                        "tid": tid,
                        "recorded": rec,
                        "v2": v2,
                        "v1_regrade": v1,
                        "asserts_ran": ran,
                    }
                )
                + "\n"
            )
    flips.close()
    with open(f"{OUT}/summary.tsv", "w") as s:
        s.write("src\tevaluation\tn\tacc_recorded\tacc_v2\tlost\tgained\n")
        for (src, label), a in sorted(agg.items()):
            s.write(
                f"{src}\t{label}\t{a[0]}\t{a[1] / a[0]:.4f}\t{a[2] / a[0]:.4f}\t{a[3]}\t{a[4]}\n"
            )
    print("wrote", f"{OUT}/summary.tsv", "evaluations:", len(agg), flush=True)


if __name__ == "__main__":
    main()
