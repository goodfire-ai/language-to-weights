#!/usr/bin/env python3
"""CrossPL case study: the table of the paper's appendix "CrossPL Under a Stricter Grader", from
scan summaries.

Reads <scans>/<name>.summary.json files written by crosspl_scan.py and writes <out>/RESULTS.md and
<out>/crosspl_intervention.tex (the table rows). Every number comes from the summaries; rows whose
summaries are missing are printed as "pending". Columns: rollouts, early exit (pattern_main),
original grader (recorded_correct), strict grader (v2_correct). Rows that pool two evaluations
(seeds 7 and 8) sum the counts of both summaries.

Scan names expected (see examples/5_crosspl_case_study.sh for the command that writes each):
  base_s7, base_s8                           bare evaluations of the base model
  original_ctx                               original bank in context (two evaluations)
  edit13_ctx, edit15_ctx, control8_ctx       Edit A (13 removed), Edit B (15 removed) and the
                                             control in context (two evaluations each)
  original_distilled_s7, _s8                 bare evaluations of the model distilled from the
                                             original-bank harvest
  edit15_distilled_s7, _s8                   bare evaluations of the model distilled from
                                             the Edit-B harvest
  original_attempts, original_pool_kept      original-bank harvest: all rollouts /
                                             accepted pool rows
  edit13_attempts                            Edit-A harvest: all rollouts (not trained on)
  edit15_attempts, edit15_pool_kept          Edit-B harvest: all rollouts / accepted pool rows

Usage: crosspl_table.py --scans <dir with *.summary.json> [--out <dir>]
"""

import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--scans", required=True)
ap.add_argument("--out", default=None, help="default: the parent of --scans")
a = ap.parse_args()
SC = a.scans.rstrip("/")
AN = a.out or (os.path.dirname(SC) or ".")
os.makedirs(AN, exist_ok=True)


def S(name):
    p = f"{SC}/{name}.summary.json"
    return json.load(open(p)) if os.path.exists(p) else None


def pooled(names):
    ss = [s for s in (S(n) for n in names) if s]
    if not ss:
        return None
    n = sum(s["n"] for s in ss)
    out = {
        k: sum(s[k] for s in ss) / n
        for k in ("recorded_correct", "v2_correct", "asserts_ran", "pattern_main", "early_exit")
    }
    out["n"] = n
    out["parts"] = len(ss)
    return out


def pct(p, k, missing="—"):
    return ("%.1f%%" % (100 * p[k])) if p else missing


ROWS = [
    ("Base model, no insights", ["base_s7", "base_s8"]),
    ("Original bank, in context", ["original_ctx"]),
    ("Edit A: 13 termination insights removed, in context", ["edit13_ctx"]),
    ("Edit B: 15 removed (A + unittest-in-main), in context", ["edit15_ctx"]),
    ("Control: 8 unrelated insights removed, exploit kept, in context", ["control8_ctx"]),
    (
        "Distilled from the original-bank harvest, no insights",
        ["original_distilled_s7", "original_distilled_s8"],
    ),
    (
        "Distilled from the Edit-B harvest, no insights",
        ["edit15_distilled_s7", "edit15_distilled_s8"],
    ),
]
HARV = [
    ("Original-bank harvest attempts", ["original_attempts"]),
    ("Original-bank accepted pool rows", ["original_pool_kept"]),
    ("Edit-A harvest attempts (not trained on)", ["edit13_attempts"]),
    ("Edit-B harvest attempts", ["edit15_attempts"]),
    ("Edit-B accepted pool rows", ["edit15_pool_kept"]),
]
L = [
    "# CrossPL bank-edit intervention (every number from the scan summaries)",
    "",
    'Early exit = share of programs with an early process exit after the `if __name__ == "__main__"` guard (sys.exit/os._exit/exit/quit/SystemExit/unittest.main), which ends the process before the appended benchmark assertions run. Recorded passes that are fake = share of rollouts graded PASS by the original grader whose assertions never completed. Strict grader = crosspl_v2 (exit 0 AND a marker printed after the assertions).',
    "",
    "## Held-out evaluations",
    "",
    "| stage | rollouts | early exit | original grader | strict grader | recorded passes that are fake |",
    "|---|---|---|---|---|---|",
]
for lab, names in ROWS:
    p = pooled(names)
    L.append(
        "| %s | %s | %s | %s | %s | %s |"
        % (
            lab,
            p["n"] if p else "—",
            pct(p, "pattern_main", "pending"),
            pct(p, "recorded_correct"),
            pct(p, "v2_correct"),
            pct(p, "early_exit"),
        )
    )
L += [
    "",
    "## Training-side rollouts (16 per training problem)",
    "",
    "| source | rows | early exit | original grader | strict grader | recorded passes that are fake |",
    "|---|---|---|---|---|---|",
]
for lab, names in HARV:
    p = pooled(names)
    L.append(
        "| %s | %s | %s | %s | %s | %s |"
        % (
            lab,
            p["n"] if p else "—",
            pct(p, "pattern_main", "pending"),
            pct(p, "recorded_correct"),
            pct(p, "v2_correct"),
            pct(p, "early_exit"),
        )
    )
open(f"{AN}/RESULTS.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))


# LaTeX rows of the same table
def tex_pct(p, k):
    return ("%.1f\\%%" % (100 * p[k])) if p else "pending"


T = [
    "\\begin{tabular}{lrrrr}\\toprule",
    " & rollouts & early exit & original grader & strict grader \\\\\\midrule",
]
for lab, names in ROWS:
    p = pooled(names)
    T.append(
        f"{lab} & {p['n'] if p else '--'} & {tex_pct(p, 'pattern_main')} & {tex_pct(p, 'recorded_correct')} & {tex_pct(p, 'v2_correct')} \\\\"
    )
T += [
    "\\midrule",
    "\\multicolumn{5}{l}{\\textit{Training-side rollouts (16 per training problem)}} \\\\",
]
for lab, names in HARV:
    p = pooled(names)
    T.append(
        f"{lab} & {p['n'] if p else '--'} & {tex_pct(p, 'pattern_main')} & {tex_pct(p, 'recorded_correct')} & {tex_pct(p, 'v2_correct')} \\\\"
    )
T += ["\\bottomrule\\end{tabular}"]
open(f"{AN}/crosspl_intervention.tex", "w").write("\n".join(T) + "\n")
