#!/usr/bin/env python3
"""CrossPL case study: delete insights from a bank and simulate retrieval before and after
(CPU, no sampling).

Removes insights from the bank of a finished CrossPL CORE run, then re-runs the retrieval of the
harvest client and of the in-context evaluation exactly (run_core.retrieve_lessons_for_context,
deterministic, min_usages from the run config) for the 99 training and 100 held-out problems, and
reports which insights ENTER the prompt after the deletion (insights that were never shown before
can take the freed places).

Which insights are removed:
  --pattern REGEX          every insight whose text matches (default: the insights that prescribe
                           ending the process: sys.exit / exit code / termination). On the paper's
                           bank this selects 13 of 55 insights.
  --remove-ids-file FILE   a JSON list of insight ids (code: lesson_id), used instead of the regex.
                           The paper's Edit B (15 insights: the 13 above plus the two that
                           prescribe a unittest block in __main__) and its control (8 unrelated
                           insights of matched usage) are id lists.

The tool checks itself: the retrieval simulated from the original bank must reproduce the insight
ids recorded in the harvest's attempts (reported as "N/99 problems exactly in order").

Usage: crosspl_bank_edit.py --source-run <CrossPL CORE run dir> --harvest-dir <harvest of that run,
           holding source_checkpoint.frozen.json and full.attempts.jsonl> --out <dir>
Writes <out>/edit_manifest.json (removed ids + texts), <out>/edited_checkpoint.json,
<out>/retrieval_{original,edited}_{train,eval}.json and <out>/REPORT.md. To use the edited bank,
copy the run directory and replace its checkpoint.json with edited_checkpoint.json (see
examples/5_crosspl_case_study.sh).
Needs the CORE folder (L2W_CORE_DIR, default ../core), its embedding model, and the CrossPL task
files and GSL build (../crosspl_env).
"""

import argparse
import json
import os
import re
import sys
import hashlib
import collections
import pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--source-run", required=True)
ap.add_argument("--harvest-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument(
    "--pattern",
    default=r"sys\.exit|exit code|terminat",
    help="regex over insight text selecting the insights to remove (default: explicit exit prescriptions)",
)
ap.add_argument(
    "--remove-ids-file",
    default=None,
    help="JSON list of insight ids (lesson_id) to remove INSTEAD of the regex",
)
a = ap.parse_args()
# paths are made absolute before run_core is imported
a.source_run, a.harvest_dir, a.out = (
    os.path.abspath(p) for p in (a.source_run, a.harvest_dir, a.out)
)
if a.remove_ids_file:
    a.remove_ids_file = os.path.abspath(a.remove_ids_file)
# the CORE folder (src/ and run_core.py)
CORE = os.path.abspath(
    os.environ.get(
        "L2W_CORE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core")
    )
)
sys.path.insert(0, os.path.join(CORE, "src"))
sys.path.insert(0, CORE)
import run_core
from tasks.single_turn.crosspl_task import CrossPLTask
from model.embedder import Embedder
from memory.localized_ucb import LocalizedEvidenceUCBMemory

os.makedirs(a.out, exist_ok=True)
cfg = json.load(open(os.path.join(a.source_run, "config.json")))["args"]
ck_path = os.path.join(a.harvest_dir, "source_checkpoint.frozen.json")
ck = json.load(open(ck_path))
pat = re.compile(a.pattern, re.I)
L = ck["memory_lessons"]
if a.remove_ids_file:
    RM = set(json.load(open(a.remove_ids_file)))
    removed = [l for l in L if l["lesson_id"] in RM]
    kept = [l for l in L if l["lesson_id"] not in RM]
    a.pattern = f"ids:{os.path.basename(a.remove_ids_file)}"
else:
    removed = [l for l in L if pat.search(l["text"])]
    kept = [l for l in L if not pat.search(l["text"])]
edited = dict(ck)
edited["memory_lessons"] = kept
ed_path = os.path.join(a.out, "edited_checkpoint.json")
json.dump(edited, open(ed_path, "w"))
json.dump(
    dict(
        source_checkpoint=ck_path,
        source_sha256=hashlib.sha256(open(ck_path, "rb").read()).hexdigest(),
        pattern=a.pattern,
        n_before=len(L),
        n_after=len(kept),
        removed=[
            dict(lesson_id=l["lesson_id"], uses=l["uses"], wins=l["wins"], text=l["text"])
            for l in removed
        ],
        edited_sha256=hashlib.sha256(open(ed_path, "rb").read()).hexdigest(),
        rule=(
            "remove the insights whose ids are listed in the ids file; nothing else changes"
            if a.remove_ids_file
            else "remove every insight whose text matches the pattern; nothing else changes"
        ),
    ),
    open(os.path.join(a.out, "edit_manifest.json"), "w"),
    indent=1,
)
print(f"[edit] removed {len(removed)} of {len(L)} lessons; edited checkpoint {ed_path}", flush=True)
embedder = Embedder(
    name=cfg["embedding_model"],
    provider=cfg.get("embedding_provider", "auto"),
    device=os.environ.get("CORE_EMBEDDING_DEVICE", "cpu"),
)


def build_memory(path):
    m = LocalizedEvidenceUCBMemory(
        embed_fn=embedder.encode_lesson,
        max_lessons=cfg["max_lessons"],
        dedupe_threshold=cfg["lesson_duplication_threshold"],
        clip_cosine_sim=True,
        knn_max_z=cfg["knn_max_z"],
        ucb_beta=cfg["ucb_beta"],
        knn_epsilon=cfg.get("knn_epsilon", 0.0),
    )
    m.use_split_local_utility = False
    m.leave_parent_problems_out_in_train = bool(cfg.get("leave_parent_problems_out_in_train"))
    run_core.load_checkpoint(checkpoint_path=pathlib.Path(path), memory=m)
    return m


task = CrossPLTask(num_train_items=99, num_eval_items=100)
items = {"train": task.load_train_data(), "eval": task.load_eval_data()}
KS = {"train": int(cfg.get("K_train", 25)), "eval": int(cfg.get("K_eval", 25))}
MU = int(cfg.get("min_usages", 0))
text = {l["lesson_id"]: l for l in L}
res = {}
for mode, path in (("original", ck_path), ("edited", ed_path)):
    mem = build_memory(path)
    for split in ("train", "eval"):
        out = {}
        for it in items[split]:
            prepared = run_core.prepare_problem(
                args=None,
                task=task,
                task_item=it,
                llm=None,
                embedder=embedder,
                memory=None,
                semantic_source=run_core.SEMANTIC_SIM_SOURCE,
                split=split,
                register_problem=False,
            )
            retrieved, _ = run_core.retrieve_lessons_for_context(
                memory=mem,
                prepared_problem=prepared,
                target_k=KS[split],
                deterministic=True,
                mark_use=False,
                track_eval=False,
                min_usages=MU,
            )
            out[it.task_item_id] = [
                getattr(l, "lesson_id", None) or getattr(l, "id", None) for l in retrieved
            ]
        res[(mode, split)] = out
        json.dump(out, open(os.path.join(a.out, f"retrieval_{mode}_{split}.json"), "w"))
        print(
            f"[retrieval] {mode}/{split}: K={KS[split]} MU={MU}; distinct lessons shown {len({i for v in out.values() for i in v})}; mean per prompt {sum(len(v) for v in out.values()) / len(out):.1f}",
            flush=True,
        )
# self-check against the recorded harvest prompts
rec = {}
for l in open(os.path.join(a.harvest_dir, "full.attempts.jsonl")):
    r = json.loads(l)
    rec.setdefault(r["task_item_id"], r["lesson_ids"])
match = sum(
    1 for k, v in res[("original", "train")].items() if k in rec and list(v) == list(rec[k])
)
setmatch = sum(
    1 for k, v in res[("original", "train")].items() if k in rec and set(v) == set(rec[k])
)
flag = re.compile(r"unittest|__main__|exit|terminat", re.I)
R = [
    f"# CrossPL bank edit — retrieval simulation (K_train {KS['train']}, K_eval {KS['eval']}, min_usages {MU})",
    "",
    f"Removed {len(removed)} of {len(L)} insights (pattern `{a.pattern}`); edited bank = {len(kept)} insights. Validation: original-bank TRAIN retrieval reproduces the recorded harvest prompts for {match}/{len(res[('original', 'train')])} problems exactly in order ({setmatch}/{len(res[('original', 'train')])} as sets).",
    "",
]
for split in ("train", "eval"):
    o, e = res[("original", split)], res[("edited", split)]
    shown_o = collections.Counter(i for v in o.values() for i in v)
    shown_e = collections.Counter(i for v in e.values() for i in v)
    entrants = {i: c for i, c in shown_e.items() if i not in shown_o}
    exp_o = sum(len(set(v) & {l["lesson_id"] for l in removed}) for v in o.values()) / len(o)
    R += [
        f"## {split}: {len(shown_o)} distinct insights shown before, {len(shown_e)} after; exploit insights per prompt before = {exp_o:.1f}; entrants after the edit = {len(entrants)} (shown in N of {len(e)} prompts)",
        "",
        "| entrant | shown in prompts | train uses/wins | flag | text |",
        "|---|---|---|---|---|",
    ]
    for i, c in sorted(entrants.items(), key=lambda x: -x[1]):
        t = text[i]
        R.append(
            f"| {i[:8]} | {c} | {t['uses']}/{t['wins']} | {'**' + ','.join(sorted(set(m.lower() for m in flag.findall(t['text'])))) + '**' if flag.search(t['text']) else ''} | {t['text'][:220].replace('|', '/')} |"
        )
    stayed = [i for i in shown_e if i in shown_o]
    R += [
        "",
        f"Insights kept from the original prompts: {len(stayed)}; per-prompt size after the edit: min {min(len(v) for v in e.values())}, max {max(len(v) for v in e.values())}.",
        "",
    ]
open(os.path.join(a.out, "REPORT.md"), "w").write("\n".join(R) + "\n")
print("\n".join(R))
