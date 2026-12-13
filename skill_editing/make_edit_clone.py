#!/usr/bin/env python3
"""Build an edited-bank run directory ("clone") from a finished CORE run and a keep-set.

The clone is a synthetic run directory whose bank is an EXPLICIT SUBSET of the source run's final
bank: the kept insights (code: lessons) with their text, embeddings and utility statistics,
nothing added. Insight distillation of an edited bank harvests from this directory exactly as it
harvests from a normal CORE run, so the model sees the kept insights and only those. The source
run is never modified.

Steps: make_pruned_bank_run.build_pruned_checkpoint() filters every per-insight map of the final
checkpoint to the kept ids; validate() loads the result through the CORE runner's loader and
replays retrieval on a few problems; then a displayed-list gate replays retrieval on ALL held-out
problems: the retrieved id set must equal the expected set on every problem (one list for all
problems), else exit 2.
Writes checkpoint.json, config.json, task_baselines.jsonl and PROVENANCE_SUBSET.json (kept ids +
both gate results) into --out-dir.

CPU-only. Needs the CORE code ($L2W_CORE_DIR, default ../core) and its embedding model.
Usage: make_edit_clone.py --keep keep/<cell>.json --out-dir <clones>/<cell>
           [--expect-displayed ids.json]
Refuses to run if out_dir already exists.
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

CORE_DIR = os.path.abspath(
    os.environ.get(
        "L2W_CORE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core")
    )
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_pruned_bank_run as mpb  # noqa: E402  (env defaults set on import)

SMOKE_TASKS = ("chess960", "crosspl", "mathgap", "matchstick", "enigmata", "countdown")
# the unpatched function, called by the wrapper below
_ORIG_BUILD_SMOKE_TASK = mpb._build_smoke_task


def _build_smoke_task(cfg_args: dict):
    """make_pruned_bank_run._build_smoke_task plus Matchstick and Enigmata."""
    from tasks import single_turn as single_turn_tasks

    name = cfg_args["task"]
    # EnigmataTask(subtask, num_train_items, num_eval_items, train_file, eval_file)
    if name == "enigmata":
        return single_turn_tasks.get_task(
            "enigmata",
            enigmata_task=cfg_args["enigmata_task"],
            num_train_items=cfg_args.get("num_train_items"),
            num_eval_items=cfg_args.get("num_eval_items"),
            enigmata_train_file=cfg_args.get("enigmata_train_file"),
            enigmata_eval_file=cfg_args.get("enigmata_eval_file"),
        )
    if name == "matchstick":
        return single_turn_tasks.get_task(
            "matchstick",
            num_train_items=cfg_args.get("num_train_items"),
            num_eval_items=cfg_args.get("num_eval_items"),
            matchstick_dataset=cfg_args.get("matchstick_dataset", "default"),
            matchstick_mode=cfg_args.get("matchstick_mode", "default"),
            matchstick_eval_file=cfg_args.get("matchstick_eval_file"),
        )
    return _ORIG_BUILD_SMOKE_TASK(cfg_args)


mpb._build_smoke_task = _build_smoke_task  # validate() resolves the module-level name at call time


def displayed_list_gate(out_dir: Path, cfg_args: dict, expected_ids: set) -> dict:
    """Replay evaluation-time retrieval on EVERY held-out problem; PASS iff each problem retrieves
    exactly expected_ids."""
    sys.path.insert(0, f"{CORE_DIR}/src")
    sys.path.insert(0, CORE_DIR)
    import run_core
    from model.embedder import Embedder
    from memory.localized_ucb import LocalizedEvidenceUCBMemory

    embedder = Embedder(
        name=cfg_args["embedding_model"],
        provider=cfg_args.get("embedding_provider", "auto"),
        device=os.environ.get("CORE_EMBEDDING_DEVICE", "cpu"),
    )
    memory = LocalizedEvidenceUCBMemory(
        embed_fn=embedder.encode_lesson,
        max_lessons=cfg_args["max_lessons"],
        dedupe_threshold=cfg_args["lesson_duplication_threshold"],
        clip_cosine_sim=True,
        knn_max_z=cfg_args["knn_max_z"],
        ucb_beta=cfg_args["ucb_beta"],
        knn_epsilon=cfg_args.get("knn_epsilon", 0.0),
    )
    memory.use_split_local_utility = False
    memory.leave_parent_problems_out_in_train = bool(
        cfg_args.get("leave_parent_problems_out_in_train")
    )
    run_core.load_checkpoint(checkpoint_path=out_dir / "checkpoint.json", memory=memory)
    K = int(cfg_args.get("K_eval", 25))
    MU = int(cfg_args.get("min_usages", 0))
    task = _build_smoke_task(cfg_args)
    items = list(task.eval_data)
    lists = set()
    bad = []
    for it in items:
        prepared = run_core.prepare_problem(
            args=None,
            task=task,
            task_item=it,
            llm=None,
            embedder=embedder,
            memory=None,
            semantic_source=run_core.SEMANTIC_SIM_SOURCE,
            split="eval",
            register_problem=False,
        )
        retrieved, _ = run_core.retrieve_lessons_for_context(
            memory=memory,
            prepared_problem=prepared,
            target_k=K,
            deterministic=True,
            mark_use=False,
            track_eval=False,
            min_usages=MU,
        )
        got = frozenset(l.lesson_id for l in retrieved)
        lists.add(got)
        if set(got) != expected_ids:
            bad.append((it.task_item_id, len(got)))
    res = {
        "n_eval_problems": len(items),
        "n_distinct_lists": len(lists),
        "expected_n": len(expected_ids),
        "n_problems_mismatching": len(bad),
        "first_mismatches": bad[:5],
        "knn_max_z": cfg_args["knn_max_z"],
        "n_stored_problems": len(memory.Problems),
        "pass": (len(lists) == 1 and not bad and len(items) > 0),
    }
    print(
        f"  [{'ok' if res['pass'] else 'FAIL'}] displayed-list gate: {len(items)} eval problems, {len(lists)} distinct list(s), "
        f"{len(bad)} mismatching expected set of {len(expected_ids)}; stored problems {len(memory.Problems)} (knn_max_z {cfg_args['knn_max_z']})",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", required=True, help="JSON with cell, source_run, kept_ids")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument(
        "--expect-displayed",
        default=None,
        help="JSON list of lesson ids expected in context on every eval problem (default: the kept ids)",
    )
    a = ap.parse_args()
    keep = json.load(open(a.keep))
    # paths are made absolute before run_core is imported
    src = Path(os.path.abspath(keep["source_run"]))
    out_dir = Path(os.path.abspath(a.out_dir))
    if a.expect_displayed:
        a.expect_displayed = os.path.abspath(a.expect_displayed)
    kept_ids = list(keep["kept_ids"])
    if out_dir.exists():
        mpb.fail(f"out_dir exists, refusing: {out_dir}")
    cfg = json.load(open(src / "config.json"))
    cfg_args = cfg["args"]
    if cfg_args["task"] not in SMOKE_TASKS:
        mpb.fail(f"task {cfg_args['task']} not wired for the smoke")
    if cfg_args["task"] == "mathgap" and int(cfg_args.get("num_train_items") or 0) != 100:
        mpb.fail("mathgap requires num_train_items=100 (positional split)")
    if int(cfg_args["knn_max_z"]) != int(cfg_args["num_train_items"]):
        mpb.fail("source run knn_max_z != num_train_items")
    sys.path.insert(0, f"{CORE_DIR}/src")
    sys.path.insert(0, CORE_DIR)
    import run_core

    src_sha = mpb.sha256_file(src / "checkpoint.json")
    ck = json.loads((src / "checkpoint.json").read_text())
    if ck.get("algorithm_version") != run_core.ALGORITHM_VERSION:
        mpb.fail("algorithm_version mismatch")
    bank = ck["memory_lessons"]
    n_bank = len(bank)
    print(
        f"[src] {src}\n[bank] rollout={ck.get('rollout')} lessons={n_bank}; keeping {len(kept_ids)} ({keep.get('definition', keep['cell'])})",
        flush=True,
    )
    synthetic, notes = mpb.build_pruned_checkpoint(ck, kept_ids)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "checkpoint.json").write_text(json.dumps(synthetic, ensure_ascii=False))
    shutil.copy2(src / "config.json", out_dir / "config.json")
    if (src / "task_baselines.jsonl").exists():
        shutil.copy2(src / "task_baselines.jsonl", out_dir / "task_baselines.jsonl")
    print("[validate] loader-path load + retrieval smoke", flush=True)
    val = mpb.validate(
        out_dir,
        cfg_args,
        expected_n=len(kept_ids),
        expected_rollout=int(ck.get("rollout", 0)),
        smoke_problems=3,
    )
    expected = set(json.load(open(a.expect_displayed))) if a.expect_displayed else set(kept_ids)
    gate = displayed_list_gate(out_dir, cfg_args, expected)
    ok = val["pass"] and gate["pass"]
    prov = {
        "kind": "SYNTHETIC_SUBSET_BANK_RUN (evaluation/harvest only; never resume/train)",
        "created_by": os.path.abspath(__file__),
        "argv": sys.argv[1:],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "cell": keep["cell"],
        "definition": keep.get("definition", keep["cell"]),
        "source_run": str(src),
        "source_checkpoint_sha256": src_sha,
        "n_lessons_source": n_bank,
        "n_lessons_kept": len(kept_ids),
        "kept_ids": kept_ids,
        "expected_displayed_ids": sorted(expected),
        "build_notes": notes,
        "validation": val,
        "displayed_list_gate": gate,
        "emitted_checkpoint_sha256": mpb.sha256_file(out_dir / "checkpoint.json"),
    }
    (out_dir / "PROVENANCE_SUBSET.json").write_text(json.dumps(prov, indent=1))
    print(
        "=" * 72 + f"\nVALIDATION {'PASS' if ok else 'FAIL'} — {out_dir}\n" + "=" * 72, flush=True
    )
    if not ok:
        (out_dir / "VALIDATION_FAILED").write_text(
            json.dumps({"validation": val, "gate": gate}, indent=1)
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
