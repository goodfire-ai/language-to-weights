#!/usr/bin/env python3
"""Build fine-tuning pools from harvested rollouts with one explicit acceptance rule.

For a cell (model x task) this script:
  1. loads the frozen training split (hash / id / split checks) and regrades every raw rollout with
     l2w.environments.score_completion, and records whether the stored grade and the
     regrade agree;
  2. reads the harvest's full.attempts.jsonl (all rollouts, kept and rejected), so the accepted set
     is rebuilt from raw outputs; the harvest must hold exactly 16 rollouts per training problem;
  3. applies the acceptance rule (POLICY below);
  4. writes training rows per trainer (Harmony-converter schema for gpt-oss-120b, chat-template
     schema for Qwen3.8-27B, and the Tinker cookbook's thinking/text schema) behind the trainer's
     token-length gate. The training prompt is the bare problem prompt: the insights that were in
     the harvest prompt are not part of the training row;
  5. writes MANIFEST.json with source hashes, counts, every rejection reason, the bank the harvest
     used and the sampling settings copied from the harvest's provenance.

Nothing in the harvest directory is modified. Output root: --out (default:
$L2W_POOLS_DIR or ./pools).

Example (one cell):
  python build_pool.py --adhoc qwen27b_mathgap --adhoc-task mathgap --adhoc-model qwen27b \
      --adhoc-guided-dir <harvest dir holding full.attempts.jsonl> --out pools
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "finetune"  # support package (src/), data/manifest.json, converters/
sys.path.insert(0, str(PROJECT / "src"))

from l2w.environments import FrozenTaskset, FrozenTasksetConfig, score_completion  # noqa: E402

# CORE repository root (relative baseline paths in run configs)
CORE_DIR = Path(os.environ.get("L2W_CORE_DIR", str(HERE.parent / "core")))
# frozen split files (finetune/export_frozen_splits.py)
DATA_DIR = Path(os.environ.get("L2W_FROZEN_DATA_DIR", str(PROJECT / "data/frozen")))
MANIFEST = PROJECT / "data/manifest.json"
MANIFEST_PATH = MANIFEST
OUT_ROOT_DEFAULT = Path(os.environ.get("L2W_POOLS_DIR", "pools"))
OSS_CONVERTERS = PROJECT / "converters"
QWEN_CONVERTERS = PROJECT / "converters"

# Tokenizers the two local trainers render with (a Hugging Face id or a local directory).
OSS_TOKENIZER = os.environ.get("L2W_OSS_TOKENIZER", "openai/gpt-oss-120b")
QWEN_TOKENIZER = os.environ.get("L2W_QWEN_TOKENIZER", "Qwen/Qwen3.8-27B")
# Trainer windows (a row longer than this is dropped whole, never truncated).
OSS_MAXLEN = 28000  # HF/PEFT trainer row cap (MAXLEN)
QWEN_MAXLEN = 34816  # packed sequence length of the Qwen3.8-27B recipe

MARKERS = (
    "<|channel|>",
    "<|message|>",
    "<|end|>",
    "<|start|>",
    "<|return|>",
    "<|call|>",
    "<think>",
    "</think>",
    "<|im_start|>",
    "<|im_end|>",
)

POLICY = {
    "id": "acceptance-rule-v1",
    "applied_identically_to_both_arms": True,
    "accept_iff": [
        "regraded correct on reasoning+final through l2w.environments.score_completion (frozen Taskset, verifiers 0.3.1, CoreSTVfTask.score)",
        "finish_reason == 'stop' (capped generations are never training targets)",
        "reasoning text non-empty and final text non-empty after strip",
        "no chat-template marker string inside reasoning or final",
        "backend-rendered token length <= MAXLEN (OSS 28000 Harmony tokens; Qwen 34816 chat tokens) and the byte-verifying converter accepts the row",
        "not an exact duplicate (reasoning+final) of an earlier accepted row in the same arm",
    ],
    "deliberately_not_applied": [
        "final-channel prediction-match check: the grading surface is reasoning+final; recorded as a diagnostic column only",
        "answer-sentinel-in-thinking check: recorded as a diagnostic column only",
        "any pool-size cap, per-problem cap, shortest-k or problem balancing: complete accepted pools are used with trajectory-uniform sampling",
    ],
    "selection_before_correctness": "16 attempts per training problem in both arms (guided harvest generated exactly 16; bare arm subsamples 16 of the pooled source baseline attempts with the recorded seed)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def pair_key(reasoning: str, final: str) -> str:
    return hashlib.sha1((reasoning.strip() + "\x00" + final.strip()).encode()).hexdigest()


_SYSTEM_BY_TID: dict[str, str | None] = {}


def load_tasks(task: str):
    tasks = FrozenTaskset(
        FrozenTasksetConfig(
            task_name=task, split="train", dataset_dir=DATA_DIR, manifest_path=MANIFEST
        )
    ).load()
    # optional per-item system message from the frozen label
    from l2w.environments import load_frozen_rows

    _SYSTEM_BY_TID.clear()
    _SYSTEM_BY_TID.update(
        {
            r["task_item_id"]: r.get("system")
            for r in load_frozen_rows(DATA_DIR, MANIFEST, task, "train")
        }
    )
    return {t.data.task_item_id: t for t in tasks}


class Renderers:
    """Backend converters used only as token-length + byte-reconstruction gates."""

    def __init__(self, model: str):
        from transformers import AutoTokenizer

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.model = model
        if model == "oss120b":
            sys.path.insert(0, str(OSS_CONVERTERS))
            # byte-verifying Harmony converter (reasoning_effort=high)
            from gpt_oss import convert_messages

            self.convert = convert_messages
            self.tok = AutoTokenizer.from_pretrained(OSS_TOKENIZER)
            self.maxlen = OSS_MAXLEN
            self.strip_fields = False  # Harmony has no boundary newlines; pass raw fields
        else:
            sys.path.insert(0, str(QWEN_CONVERTERS))
            from qwen38 import convert_messages_low  # reasoning_effort=low render

            self.convert = convert_messages_low
            self.tok = AutoTokenizer.from_pretrained(QWEN_TOKENIZER, trust_remote_code=True)
            self.maxlen = QWEN_MAXLEN
            self.strip_fields = True  # the chat template re-adds the boundary newlines

    def messages(
        self, prompt: str, reasoning: str, final: str, system: str | None = None
    ) -> list[dict]:
        r, f = (reasoning.strip(), final.strip()) if self.strip_fields else (reasoning, final)
        head = [{"role": "system", "content": system}] if system else []  # optional system message
        return head + [
            {"role": "user", "content": prompt},
            {"role": "assistant", "thinking": r, "content": f},
        ]

    def token_length(self, messages: list[dict]) -> tuple[int | None, int | None, str | None]:
        """(total tokens, supervised tokens, error) — error means the converter rejected the row."""
        try:
            out = self.convert(messages, self.tok)
        except Exception as e:  # the converter raises on rows it cannot reconstruct byte for byte
            return None, None, f"{type(e).__name__}: {e}"[:200]
        return len(out["input_ids"]), int(sum(out["loss_mask"])), None


def tinker_row(
    prompt: str, reasoning: str, final: str, strip: bool, system: str | None = None
) -> dict:
    r, f = (reasoning.strip(), final.strip()) if strip else (reasoning, final)
    return {
        "messages": ([{"role": "system", "content": system}] if system else [])
        + [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": r}, {"type": "text", "text": f}],
            },
        ]
    }


def run_generation_counts(run_dir: Path) -> dict:
    """Training generations of a CORE run, including baseline attempts loaded from another run."""
    cfg = json.loads((run_dir / "config.json").read_text()).get("args", {})
    out = {
        "run_dir": str(run_dir),
        "solve_rollouts": 0,
        "admission_rollouts": 0,
        "reflections": 0,
        "baseline_attempts": 0,
        "baseline_source": None,
        "eval_generations": 0,
        "episodes": 0,
    }
    op = run_dir / "outputs.jsonl"
    if op.exists():
        for r in rows(op):
            out["episodes"] += 1
            out["solve_rollouts"] += int(r.get("solve_rollout_count") or 0)
            out["admission_rollouts"] += int(r.get("admission_rollout_count") or 0)
    rp = run_dir / "reflections.jsonl"
    if rp.exists():
        out["reflections"] = sum(1 for _ in rows(rp))
    if cfg.get("run_baseline_train", True) and (run_dir / "baseline_train.jsonl").exists():
        out["baseline_attempts"] = sum(
            1 for r in rows(run_dir / "baseline_train.jsonl") if "task_item_id" in r
        )
        out["baseline_source"] = "generated_in_run"
    elif cfg.get("load_baseline_train_from"):
        src = Path(cfg["load_baseline_train_from"])
        if not src.is_absolute():
            src = CORE_DIR / src
        out["baseline_attempts"] = (
            sum(1 for r in rows(src) if "task_item_id" in r) if src.exists() else None
        )
        out["baseline_source"] = f"imported_from:{src}"
    vp = run_dir / "validation.jsonl"
    if vp.exists():
        for r in rows(vp):
            for run in r.get("detailed_results") or []:
                out["eval_generations"] += len(run.get("details") or [])
    out["training_generations_logical"] = (
        out["solve_rollouts"]
        + out["admission_rollouts"]
        + out["reflections"]
        + (out["baseline_attempts"] or 0)
    )
    out["config_extract"] = {
        k: cfg.get(k)
        for k in (
            "task",
            "num_train_items",
            "knn_max_z",
            "K_train",
            "K_eval",
            "min_usages",
            "max_rollouts",
            "seed",
            "solve_temperature",
            "solve_top_p",
            "solve_tokens",
            "reflection_reasoning_effort",
            "run_baseline_train",
            "load_baseline_train_from",
            "run_tag",
        )
    }
    return out


def diagnostics(task_obj, reasoning: str, final: str, pred: str) -> dict:
    """Diagnostic columns only (never used to reject)."""
    try:
        from core_singleturn.grading import get_grader

        final_pred = get_grader(task_obj.data.core_task).parse_answer(final)
    except Exception:
        final_pred = None
    tail = [x.strip() for x in reasoning.splitlines() if x.strip()]
    return {
        "final_parses_to_pred": (
            None
            if final_pred is None
            else " ".join(str(final_pred).split()) == " ".join(str(pred).split())
        ),
        "answer_sentinel_ends_thinking": bool(
            tail and tail[-1].lower().startswith("the final answer is")
        ),
    }


async def grade_and_gate(
    records: list[dict], tasks: dict, renderer: Renderers, arm: str, stats: Counter
) -> list[dict]:
    seen = set()
    kept = []
    for rec in records:
        tid = rec["task_item_id"]
        task_obj = tasks[tid]
        scored = await score_completion(task_obj, reasoning=rec["reasoning"], final=rec["final"])
        rec["regraded_correct"] = scored.is_correct
        rec["regraded_reward"] = scored.reward
        rec["regraded_prediction"] = scored.prediction
        rec["stored_regraded_agree"] = (rec.get("stored_correct") is None) or (
            bool(rec["stored_correct"]) == scored.is_correct
        )
        if not rec["stored_regraded_agree"]:
            stats["stored_regraded_disagree"] += 1
        rec.update(diagnostics(task_obj, rec["reasoning"], rec["final"], scored.prediction))
        reason = None
        if not scored.is_correct:
            reason = "incorrect"
        elif rec["finish_reason"] != "stop":
            reason = "not_finished"
        elif not rec["reasoning"].strip() or not rec["final"].strip():
            reason = "empty_channel"
        elif any(m in rec["reasoning"] or m in rec["final"] for m in MARKERS):
            reason = "marker_in_field"
        else:
            msgs = renderer.messages(
                rec["prompt"], rec["reasoning"], rec["final"], rec.get("system")
            )
            n_tok, n_sup, err = renderer.token_length(msgs)
            rec["train_tokens"], rec["supervised_tokens"] = n_tok, n_sup
            if err:
                reason = "converter_reject"
                rec["converter_error"] = err
            elif n_tok > renderer.maxlen:
                reason = "over_maxlen"
            else:
                k = pair_key(rec["reasoning"], rec["final"])
                if k in seen:
                    reason = "duplicate"
                seen.add(k)
        rec["accepted"] = reason is None
        rec["reject_reason"] = reason
        stats["considered"] += 1
        stats["accepted" if reason is None else f"drop_{reason}"] += 1
        if reason is None:
            kept.append(rec)
    return kept


def excluded_train_ids(task: str) -> set[str]:
    """Train-item exclusions recorded in data/manifest.json (crosspl train:335, whose prompt is
    byte-identical to eval:342). The frozen loader already drops them from the Taskset; this script
    drops their rollouts the same way."""
    m = json.loads(MANIFEST_PATH.read_text())
    return set(m["tasks"].get(task, {}).get("excluded_train_ids", []))


def guided_records(cell: dict, tasks: dict, limit: int | None) -> tuple[list[dict], dict]:
    d = cell["guided_dir"]
    prov = json.loads((d / "PROVENANCE.json").read_text())
    src_cfg = json.loads((d / "source_config.frozen.json").read_text())
    records = []
    per_problem = Counter()
    excluded = excluded_train_ids(cell["task"])
    n_excluded = 0
    for i, r in enumerate(rows(d / "full.attempts.jsonl")):
        if limit and i >= limit:
            break
        tid = str(r.get("task_item_id") or r["id"])
        if tid in excluded:
            n_excluded += 1
            continue
        if tid not in tasks:
            raise ValueError(f"guided attempt for non-training item {tid}")
        raw, reasoning = r["raw_text"] or "", r.get("reasoning_text") or ""
        if not raw.startswith(reasoning):
            raise ValueError(
                f"raw_text does not start with reasoning_text for {tid} seed {r.get('seed')}"
            )
        final = raw[len(reasoning) :]
        prompt = tasks[tid].data.prompt
        if r.get("problem") and r["problem"] not in prompt:
            raise ValueError(f"harvest problem text not found in frozen prompt for {tid}")
        # optional per-item system message; carried into every training row when the
        # task defines one
        system = item_system(tasks[tid])
        if system is not None and r.get("system") not in (None, system):
            raise ValueError(f"harvest system message differs from the frozen task's for {tid}")
        per_problem[tid] += 1
        records.append(
            {
                "arm": "guided",
                "task_item_id": tid,
                "prompt": prompt,
                "system": system,
                "reasoning": reasoning,
                "final": final,
                "finish_reason": r.get("finish_reason"),
                "stored_correct": r.get("correct", r.get("held")),
                "stored_prediction": r.get("prediction"),
                "sample_seed": r.get("seed"),
                "lesson_ids": r.get("lesson_ids") or [],
                "n_lessons": r.get("n_lessons"),
                "source_file": str(d / "full.attempts.jsonl"),
                "source_line": i,
            }
        )
    if not limit and (set(per_problem) != set(tasks) or set(per_problem.values()) != {16}):
        raise ValueError(
            f"guided attempt allocation is not 16 x {len(tasks)}: {len(per_problem)} problems, counts {sorted(set(per_problem.values()))}"
        )
    effort = None
    bp = d / "byteprobe.json"
    if bp.exists():
        effort = json.loads(bp.read_text()).get("effort")
    args = src_cfg.get("args", {})
    meta = {
        "harvest_dir": str(d),
        "provenance": prov,
        "excluded_train_ids": sorted(excluded),
        "excluded_attempts_dropped": n_excluded,
        "source_hashes": {
            n: sha256_file(d / n)
            for n in (
                "full.attempts.jsonl",
                "PROVENANCE.json",
                "source_config.frozen.json",
                "source_checkpoint.frozen.json",
            )
            if (d / n).exists()
        },
        "bank": {
            "n_lessons": prov.get("n_lessons"),
            "checkpoint_sha256": prov.get("checkpoint_sha256"),
            "knn_max_z": args.get("knn_max_z"),
            "num_train_items": args.get("num_train_items"),
            "K_train": args.get("K_train"),
            "K_eval": args.get("K_eval"),
            "min_usages": args.get("min_usages"),
            "retrieval": prov.get("retrieval"),
        },
        "effective_generation_settings": {
            "harvest_preset": prov.get("preset"),
            "harvest_max_tokens": prov.get("max_tokens"),
            # as recorded by the harvest client
            "reasoning_effort": effort
            or (prov.get("preset") or {}).get("reasoning_effort")
            or (prov.get("preset") or {}).get("chat_template_reasoning_effort"),
            "model_snapshot": prov.get("model_snapshot"),
            "note": "lesson-conditioned prompt = task template with the harvest's frozen top-25 list; SFT targets use the bare prompt",
        },
    }
    return records, meta


def item_system(task_item) -> str | None:
    """Per-item system message for tasks that define one, else None."""
    return _SYSTEM_BY_TID.get(task_item.data.task_item_id) or None


def bare_records(cell: dict, tasks: dict, limit: int | None) -> tuple[list[dict], dict]:
    prov = json.loads(cell["bare_provenance"].read_text())
    # schema-driven: a provenance file lists either source FILES under "sources" or source RUN DIRS
    # under "inputs" (baseline_train.jsonl in each).
    if "sources" in prov:
        sources = [Path(s) for s in prov["sources"]]
    else:
        sources = [Path(s) / "baseline_train.jsonl" for s in prov["inputs"]]
    seed, per = int(prov.get("seed", 1234)), int(prov.get("subsample_per_problem", 16))
    by_problem: dict[str, list[dict]] = {}
    n_read = 0
    for si, src in enumerate(sources):
        for li, r in enumerate(rows(src)):
            if "task_item_id" not in r:
                continue
            n_read += 1
            r["_src"], r["_line"] = si, li
            by_problem.setdefault(str(r["task_item_id"]), []).append(r)
    excluded = excluded_train_ids(cell["task"])
    dropped_excluded = {k: len(v) for k, v in by_problem.items() if k in excluded}
    by_problem = {k: v for k, v in by_problem.items() if k not in excluded}
    if set(by_problem) != set(tasks):
        raise ValueError("bare sources do not cover exactly the frozen training items")
    short = {t: len(v) for t, v in by_problem.items() if len(v) < per}
    if short:
        raise ValueError(f"bare sources have < {per} attempts for {len(short)} problems")
    rng = random.Random(seed)
    records = []
    for tid in sorted(by_problem):
        attempts = by_problem[tid]
        rng.shuffle(attempts)
        for r in attempts[:per]:
            prompt = tasks[tid].data.prompt
            if r.get("prompt") != prompt:
                raise ValueError(f"bare source prompt differs from frozen prompt for {tid}")
            records.append(
                {
                    "arm": "bare",
                    "task_item_id": tid,
                    "prompt": prompt,
                    "system": item_system(tasks[tid]),
                    "reasoning": r.get("primary_reasoning_text") or "",
                    "final": r.get("primary_final_text") or "",
                    "finish_reason": r.get("primary_finish_reason"),
                    "stored_correct": r.get("is_correct"),
                    "stored_prediction": r.get("prediction"),
                    "prediction_source": r.get("prediction_source"),
                    "sample_seed": None,
                    "lesson_ids": [],
                    "n_lessons": 0,
                    "source_file": str(sources[r["_src"]]),
                    "source_line": r["_line"],
                    "source_phase": r.get("source_phase"),
                    "baseline_run": r.get("baseline_run"),
                }
            )
    if limit:
        records = records[:limit]
    meta = {
        "excluded_train_ids_dropped": dropped_excluded,
        "provenance_file": str(cell["bare_provenance"]),
        "provenance": prov,
        "sources": [{"path": str(s), "sha256": sha256_file(s)} for s in sources],
        "selection": {
            "algorithm": "pool sources in recorded order; random.Random(seed); for problem in sorted ids: shuffle attempts, take first N",
            "seed": seed,
            "per_problem": per,
            "physical_source_attempts": n_read,
            "selected_attempts": len(records) if not limit else len(tasks) * per,
        },
        "effective_generation_settings": {
            "note": "bare baseline phase of the source CORE runs; effective sampling per run config.json + driver env",
            "per_source_config": [
                run_generation_counts(Path(str(s)).parent)["config_extract"] for s in sources
            ],
        },
    }
    return records, meta


def write_jsonl(path: Path, items: list[dict]) -> str:
    with path.open("w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return sha256_file(path)


async def process_cell(name: str, cell: dict, out_root: Path, limit: int | None) -> dict:
    t0 = time.time()
    tasks = load_tasks(cell["task"])
    renderer = Renderers(cell["model"])
    cell_out = out_root / name
    result = {
        "cell": name,
        "model": cell["model"],
        "task": cell["task"],
        "policy": POLICY,
        "arms": {},
    }
    if cell.get("guided_dir"):
        g_records, g_meta = guided_records(cell, tasks, limit)
        arms_in = [("guided", g_records, g_meta)]
    else:  # cell without a harvest directory
        g_records, g_meta, arms_in = [], None, []
    if cell.get("bare_provenance"):
        b_records, b_meta = bare_records(cell, tasks, limit)
        arms_in.append(("bare", b_records, b_meta))
    for arm, records, meta in arms_in:
        stats: Counter = Counter()
        kept = await grade_and_gate(records, tasks, renderer, arm, stats)
        d = cell_out / arm
        d.mkdir(parents=True, exist_ok=True)
        hashes = {
            "normalized.jsonl": write_jsonl(d / "normalized.jsonl", records),
            "kept.jsonl": write_jsonl(d / "kept.jsonl", kept),
        }
        backend_rows = [
            {
                "messages": renderer.messages(
                    r["prompt"], r["reasoning"], r["final"], r.get("system")
                ),
                "meta": {
                    "task_item_id": r["task_item_id"],
                    "arm": arm,
                    "cell": name,
                    "train_tokens": r.get("train_tokens"),
                    "supervised_tokens": r.get("supervised_tokens"),
                    "sample_seed": r.get("sample_seed"),
                    "n_lessons": r.get("n_lessons"),
                },
            }
            for r in kept
        ]
        backend_file = "train_oss_hf.jsonl" if cell["model"] == "oss120b" else "train_qwen.jsonl"
        hashes[backend_file] = write_jsonl(d / backend_file, backend_rows)
        hashes["train_tinker.jsonl"] = write_jsonl(
            d / "train_tinker.jsonl",
            [
                tinker_row(
                    r["prompt"], r["reasoning"], r["final"], renderer.strip_fields, r.get("system")
                )
                for r in kept
            ],
        )
        covered = len({r["task_item_id"] for r in kept})
        toks = [r["train_tokens"] for r in kept if r.get("train_tokens")]
        sup = [r["supervised_tokens"] for r in kept if r.get("supervised_tokens")]
        arm_manifest = {
            **meta,
            "stats": dict(stats),
            "accepted_rows": len(kept),
            "problems_covered": covered,
            "accepted_per_problem_histogram": dict(
                Counter(Counter(r["task_item_id"] for r in kept).values())
            ),
            "train_tokens": {
                "total": sum(toks),
                "mean": (sum(toks) / len(toks)) if toks else None,
                "max": max(toks) if toks else None,
            },
            "supervised_tokens": {
                "total": sum(sup),
                "mean": (sum(sup) / len(sup)) if sup else None,
            },
            "diagnostic_only": {
                "final_parses_to_pred_false_among_accepted": sum(
                    1 for r in kept if r.get("final_parses_to_pred") is False
                ),
                "answer_sentinel_ends_thinking_among_accepted": sum(
                    1 for r in kept if r.get("answer_sentinel_ends_thinking")
                ),
            },
            "output_hashes": hashes,
            "maxlen_tokens": renderer.maxlen,
            "field_strip_convention": renderer.strip_fields,
        }
        result["arms"][arm] = arm_manifest
    # generation counts per arm: the source CORE run plus the harvest
    src_run = Path(g_meta["provenance"]["source_run"]) if g_meta else None
    core_counts = (
        run_generation_counts(src_run)
        if (src_run and src_run.exists())
        else {"run_dir": str(src_run), "missing": True}
    )
    result["ancestry"] = {
        "guided": (
            {
                "core_run": core_counts,
                "harvest_attempts": len(g_records),
                "inherited_training_generations": (
                    core_counts.get("training_generations_logical") or 0
                )
                + len(g_records),
                "note": "CORE run baseline+solve+admission+reflection generations plus the 16x100 lesson-conditioned harvest; eval generations excluded",
            }
            if g_meta
            else {"skipped": "bare-only cell (no guided harvest)"}
        ),
        "bare": (
            {
                "selected_attempts": len(b_records),
                "physical_source_attempts": b_meta["selection"]["physical_source_attempts"],
                "inherited_training_generations": len(b_records),
                "note": "the selected bare attempts",
            }
            if "bare" in result["arms"]
            else {"skipped": "guided-only cell (no bare provenance)"}
        ),
    }
    result["elapsed_s"] = round(time.time() - t0, 1)
    (cell_out / "MANIFEST.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    return result


async def main_async(args) -> None:
    assert args.adhoc_task and (args.adhoc_guided_dir or args.adhoc_bare_provenance), (
        "--adhoc needs --adhoc-task and --adhoc-guided-dir and/or --adhoc-bare-provenance"
    )
    cell = dict(
        model=args.adhoc_model,
        task=args.adhoc_task,
        guided_dir=args.adhoc_guided_dir,
        bare_provenance=args.adhoc_bare_provenance,
        bare_kind=args.adhoc_bare_kind,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    res = await process_cell(args.adhoc, cell, args.out, args.canary)
    print(
        f"[{args.adhoc}] "
        + json.dumps(
            {
                arm: {
                    "accepted_rows": a["accepted_rows"],
                    "problems_covered": a["problems_covered"],
                    "stats": a["stats"],
                }
                for arm, a in res["arms"].items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--adhoc",
        required=True,
        help="name of the pool; it is built from the harvest directory --adhoc-guided-dir",
    )
    ap.add_argument("--adhoc-task", default=None)
    ap.add_argument("--adhoc-model", default="qwen27b", choices=("qwen27b", "oss120b"))
    ap.add_argument("--adhoc-guided-dir", type=Path, default=None)
    ap.add_argument("--adhoc-bare-provenance", type=Path, default=None)
    ap.add_argument("--adhoc-bare-kind", default="qwen", choices=("qwen", "run_dirs"))
    ap.add_argument("--out", type=Path, default=OUT_ROOT_DEFAULT)
    ap.add_argument(
        "--canary",
        type=int,
        default=None,
        help="process only the first N attempts per arm (script smoke test)",
    )
    asyncio.run(main_async(ap.parse_args()))
