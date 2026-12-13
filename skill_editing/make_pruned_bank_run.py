#!/usr/bin/env python3
"""Helpers for building an edited-bank run directory from a finished CORE run (used by
make_edit_clone.py).

build_pruned_checkpoint() filters every per-insight map of the run's final checkpoint to a kept set
of insight ids (code: lessons):
- memory_lessons: the kept insights verbatim (embedding and creation-time fields included), except
  eval_uses/eval_wins = 0 (diagnostic counters).
- lesson_prior: filtered to the kept ids, values verbatim (it drives the min_usages gate).
  lesson_out_prior, when present, is filtered the same way.
- problem_table: columns filtered to the kept ids, empty rows dropped. Problems, task_baselines,
  task_reward_baselines: verbatim.
- episode / rollout / advantage_type / fix_train_task_baselines / ucb_total_retrieval_events:
  copied. past_attempts: []. training_state: dropped; the directory is for evaluation and
  harvesting only.

validate() loads the result through the CORE runner's own loader (run_core.load_checkpoint) and
replays evaluation-time retrieval on a few held-out problems: every problem must retrieve exactly
min(K_eval, number of insights passing the min_usages gate) insights.

The CORE code is imported from $L2W_CORE_DIR (default: ../core next to this folder). Environment
defaults below are set with setdefault, so the caller's environment wins (e.g. HF_HUB_OFFLINE=0 to
let the embedding model download)."""

import hashlib
import os
import sys
import time
from pathlib import Path

CORE_DIR = os.path.abspath(
    os.environ.get(
        "L2W_CORE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core")
    )
)

os.environ.setdefault("CORE_EMBEDDING_DEVICE", "cpu")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

# Tasks whose get_task kwargs are wired in _build_smoke_task below (the smoke is
# retrieval-only, no grading).
SMOKE_TASK_ALLOWLIST = ("chess960", "crosspl", "mathgap", "countdown", "mathconstruct")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fail(msg: str) -> "NoReturn":  # noqa: F821
    print(f"[make_pruned_bank_run] FATAL: {msg}", flush=True)
    sys.exit(1)


def build_pruned_checkpoint(source_ckpt: dict, kept_ids: list[str]) -> tuple[dict, dict]:
    """Filter every per-lesson map of the FINAL checkpoint to kept_ids; counters stay
    consistent with the emitted list. Exits with an error on any inconsistency."""
    if len(kept_ids) != len(set(kept_ids)):
        fail("duplicate lesson ids in the kept set")
    id_set = set(kept_ids)
    final_by_id = {l["lesson_id"]: l for l in source_ckpt["memory_lessons"]}
    missing = id_set - set(final_by_id)
    if missing:
        fail(f"kept ids absent from the final checkpoint: {sorted(missing)[:5]} ...")
    prior = source_ckpt.get("lesson_prior", {})
    missing_prior = id_set - set(prior)
    if missing_prior:
        # The min_usages gate reads lesson_prior: every kept lesson needs a prior row.
        fail(f"kept ids absent from lesson_prior: {sorted(missing_prior)[:5]} ...")

    # Bank order is preserved from the source checkpoint.
    memory_lessons = []
    for l in source_ckpt["memory_lessons"]:
        if l["lesson_id"] not in id_set:
            continue
        entry = dict(l)  # verbatim: emb, from_correct, parse_origin, origin_problem_emb...
        entry["eval_uses"] = 0  # diagnostic counters, reset
        entry["eval_wins"] = 0
        memory_lessons.append(entry)

    problem_table = {}
    dropped_cells = 0
    for p_id, row in source_ckpt.get("problem_table", {}).items():
        kept = {lid: v for lid, v in row.items() if lid in id_set}
        dropped_cells += len(row) - len(kept)
        if kept:  # empty rows dropped
            problem_table[p_id] = kept

    synthetic = {
        "algorithm_version": source_ckpt["algorithm_version"],
        "episode": source_ckpt["episode"],
        "rollout": source_ckpt.get("rollout"),
        "memory_lessons": memory_lessons,
        "Problems": source_ckpt.get("Problems", {}),
        "problem_table": problem_table,
        "lesson_prior": {lid: v for lid, v in prior.items() if lid in id_set},
        "task_baselines": source_ckpt.get("task_baselines", {}),
        "task_reward_baselines": source_ckpt.get("task_reward_baselines", {}),
        "past_attempts": [],
        "advantage_type": source_ckpt.get("advantage_type", "per-lesson"),
        "fix_train_task_baselines": source_ckpt.get("fix_train_task_baselines", True),
        "ucb_total_retrieval_events": source_ckpt.get("ucb_total_retrieval_events", 0.0),
        "timestamp": time.time(),
    }
    if "lesson_out_prior" in source_ckpt:  # keep, filtered
        synthetic["lesson_out_prior"] = {
            lid: v for lid, v in source_ckpt["lesson_out_prior"].items() if lid in id_set
        }

    notes = {
        "n_lessons_kept": len(memory_lessons),
        "n_lessons_final_checkpoint": len(source_ckpt["memory_lessons"]),
        "problem_table_rows": len(problem_table),
        "problem_table_cells_dropped": dropped_cells,
        "judgment_calls": [
            "eval_uses/eval_wins zeroed (diagnostic counters)",
            "past_attempts emptied",
            "training_state dropped (the directory is for evaluation and harvesting only)",
            "Problems/task_baselines/task_reward_baselines verbatim (per-problem)",
            "ucb_total_retrieval_events copied",
        ],
    }
    return synthetic, notes


def _build_smoke_task(cfg_args: dict):
    """Construct the run's own task from its saved config (tasks.single_turn.get_task)."""
    from tasks import single_turn as single_turn_tasks

    task_name = cfg_args["task"]
    if task_name not in SMOKE_TASK_ALLOWLIST:
        fail(
            f"retrieval-smoke task wiring covers {SMOKE_TASK_ALLOWLIST}; source run task = "
            f"{task_name!r}. Extend deliberately (wire its get_task kwargs + validate) "
            "before using on other tasks."
        )
    if task_name == "mathgap" and int(cfg_args.get("num_train_items") or 0) != 100:
        # the single-file split is positional
        fail(
            f"mathgap requires num_train_items=100 (positional split); config has "
            f"{cfg_args.get('num_train_items')!r}"
        )
    return single_turn_tasks.get_task(
        task_name,
        num_train_items=cfg_args.get("num_train_items"),
        num_eval_items=cfg_args.get("num_eval_items"),
        chess960_train_file=cfg_args.get("chess960_train_file"),
        chess960_eval_file=cfg_args.get("chess960_eval_file"),
        crosspl_train_file=cfg_args.get("crosspl_train_file"),
        crosspl_eval_file=cfg_args.get("crosspl_eval_file"),
        crosspl_timeout_s=cfg_args.get("crosspl_timeout_s"),
        countdown_mode=cfg_args.get("countdown_mode", "v1-n6mul"),
        countdown_train_file=cfg_args.get("countdown_train_file"),
        countdown_eval_file=cfg_args.get("countdown_eval_file"),
        mathconstruct_train_file=cfg_args.get("mathconstruct_train_file"),
        mathconstruct_eval_file=cfg_args.get("mathconstruct_eval_file"),
        mathconstruct_grade_timeout_s=cfg_args.get("mathconstruct_grade_timeout_s"),
    )


def validate(
    out_dir: Path, cfg_args: dict, expected_n: int, expected_rollout: int, smoke_problems: int
) -> dict:
    """Load the synthetic checkpoint through the CORE runner's loader and smoke the evaluation-time
    retrieval: held-out items, split="eval", register_problem=False, K_eval, deterministic=True,
    mark_use=False, the run's min_usages; track_eval=False keeps the smoke side-effect-free."""
    sys.path.insert(0, f"{CORE_DIR}/src")
    sys.path.insert(0, CORE_DIR)
    import run_core
    from model.embedder import Embedder
    from memory.localized_ucb import LocalizedEvidenceUCBMemory

    results = {"checks": [], "pass": True}

    def check(name, ok, detail=""):
        results["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)})
        if not ok:
            results["pass"] = False
        print(
            f"  [{'ok' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail else ''}", flush=True
        )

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

    # (a) loads without error through run_core.load_checkpoint
    try:
        start_episode, start_rollout, has_rollout, past_attempts, training_state = (
            run_core.load_checkpoint(checkpoint_path=out_dir / "checkpoint.json", memory=memory)
        )
        check("load_checkpoint", True, f"episode={start_episode} rollout={start_rollout}")
    except Exception as e:  # noqa: BLE001 - the whole point is to report ANY load failure
        check("load_checkpoint", False, repr(e))
        return results

    # (b) lesson count == kept count; stats maps consistent with the emitted list
    ids = {l.lesson_id for l in memory.lessons}
    check(
        "n_lessons == kept count",
        len(memory.lessons) == expected_n,
        f"{len(memory.lessons)} vs {expected_n}",
    )
    check(
        "rollout == source final rollout",
        start_rollout == expected_rollout,
        f"{start_rollout} vs {expected_rollout}",
    )
    check(
        "lesson_prior ids == lesson ids",
        set(memory.lesson_prior) == ids,
        f"{len(memory.lesson_prior)} priors",
    )
    pt_ids = set()
    for row in memory.problem_table.values():
        pt_ids |= set(row)
    check(
        "problem_table columns subset of lesson ids",
        pt_ids <= ids,
        f"{len(pt_ids)} distinct columns",
    )
    check("past_attempts emptied", len(past_attempts) == 0, f"{len(past_attempts)}")
    check("training_state dropped", training_state is None, repr(training_state))

    # (c) retrieval smoke with K_eval/min_usages from the run's config. Expected count per problem =
    # min(K, #gate-passers): the gate keeps only insights with lesson_prior N_global >= min_usages,
    # then the deterministic path returns the top K, so a bank smaller than K must return the whole
    # gated bank without error, never pad or raise.
    K = int(cfg_args.get("K_eval", 25))
    MU = int(cfg_args.get("min_usages", 0))
    n_gate = sum(1 for lid in ids if memory.lesson_prior.get(lid, (0.0, 0.0))[1] >= MU)
    expected_retrieved = min(K, n_gate)
    print(
        f"  [info] min_usages gate (>= {MU} N_global): {n_gate}/{len(ids)} kept lessons "
        f"pass -> expect exactly min(K={K}, {n_gate}) = {expected_retrieved} per problem",
        flush=True,
    )
    check("gate passers >= 1", n_gate >= 1, f"{n_gate}")
    task = _build_smoke_task(cfg_args)
    items = list(task.eval_data)[:smoke_problems]
    check(f"eval_data has >= {smoke_problems} items", len(items) == smoke_problems, f"{len(items)}")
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
        retrieved, _diag = run_core.retrieve_lessons_for_context(
            memory=memory,
            prepared_problem=prepared,
            target_k=K,
            deterministic=True,
            mark_use=False,
            track_eval=False,
            min_usages=MU,
        )
        ctx = run_core._format_lesson_context_from_objects(retrieved)
        check(
            f"retrieval smoke {it.task_item_id}",
            len(retrieved) == expected_retrieved and len(retrieved) >= 1,
            f"{len(retrieved)} lessons (expected {expected_retrieved}; K={K}, "
            f"min_usages={MU}), ctx {len(ctx or '')} chars",
        )
    results["retrieval"] = {
        "K_eval": K,
        "min_usages": MU,
        "n_gate_passers": n_gate,
        "expected_retrieved": expected_retrieved,
        "n_smoke_problems": len(items),
    }
    return results
