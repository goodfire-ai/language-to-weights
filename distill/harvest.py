#!/usr/bin/env python3
"""Insight-conditioned harvest for the capability tasks (Qwen3.8-27B and gpt-oss-120b).

Loads a finished CORE run's checkpointed insight bank (code: "lessons"), retrieves insights
for every training problem exactly as the run does (the run's own deterministic retrieval,
no exploration bonus, no utility update), and samples N rollouts per problem with those
insights in the prompt.

Outputs (prefix = --out):
  <out>.attempts.jsonl  every rollout, kept and rejected (raw text, reasoning text, grade, finish
                        reason, the ids of the insights that were in the prompt)
  <out>.records.jsonl   rollouts that are correct and ended with a stop token
  <out>.stats.json      counts
  PROVENANCE.json, source_checkpoint.frozen.json, source_config.frozen.json  (next to <out>):
                        the bank the rollouts were generated with, copied before anything else runs.

The pool builder (build_pool.py) reads <out>.attempts.jsonl and applies the acceptance rule
itself. The model is served behind an OpenAI-compatible endpoint (--base-url); the CORE package is
found through L2W_CORE_DIR (default: ../core).

--task selects the training problems, which are those of the CORE run:
  mathgap        MathgapTask(num_train_items=100, num_eval_items=0)
  matchstick     MatchstickTask(num_train_items=100, num_eval_items=0, mode=--matchstick-mode)
  countdown      CountdownTask(num_train_items=100, num_eval_items=0, mode="v1-n6mul")
  chess960       Chess960Task(num_train_items=100, num_eval_items=0)
  enigmata       EnigmataTask(--enigmata-task, num_train_items=100, num_eval_items=0, --train-file,
                 --eval-file); the source run's config must carry the same three settings
  mathconstruct  MathConstructTask(num_train_items=60, num_eval_items=0); grading runs the task's
                 subprocess checker
  crosspl        CrossPLTask(num_train_items=99, num_eval_items=100): the constructor loads both
                 files, the harvest uses the training problems. It needs the task files and
                 the GSL build of ../crosspl_env (CROSSPL_DATA_DIR, CROSSPL_GSL_PREFIX), because
                 grading executes each candidate program with the benchmark's assertions in a
                 child process (the interpreter running this script; it needs numpy). The grader
                 is the benchmark's original one (exit code 0).

--model-family selects what differs between the two models:
  qwen     Records hold the bare prompt as the user message and
           "<think>\n{reasoning}\n</think>\n\n{final}" as the assistant message. Top-k and
           reasoning effort are sent by this client, which reads them from its environment
           (SGLANG_DEFAULT_TOP_K=20, SGLANG_CHAT_TEMPLATE_REASONING_EFFORT=low; see examples/).
  gpt-oss  No top-k is sent; reasoning effort is sent as a request field
           (SGLANG_REASONING_EFFORT=high). Records store the raw fields (reasoning_text,
           final_text, raw_text) and the bare prompt, because gpt-oss uses Harmony channels;
           targets are assembled at pool-build time.

The grade written by this client (the pool builder regrades every rollout itself) is taken on the
raw text, reasoning plus final answer, as in the CORE runner. CrossPL is graded on the final answer
only, and Enigmata with gpt-oss on the final answer when there is one.
--dry-run stops after retrieval."""

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

TASKS = ("mathgap", "matchstick", "countdown", "chess960", "enigmata", "mathconstruct", "crosspl")
RECORDS_FORMAT = {
    "qwen": "assembled target (build_assistant_target)",
    "gpt-oss": "raw fields (reasoning_text/final_text/raw_text); targets are assembled at "
    "pool-build time",
}
GRADING = {
    "raw": "raw_text (reasoning + final answer), as in the CORE runner",
    "final": "final answer only",
    "final_or_raw": "final answer when present, else raw_text",
}


def build_assistant_target(reasoning_text: str, final_text: str, raw_text: str) -> str:
    """Preserve reasoning in the model's think-format; fall back to answer/raw."""
    reasoning = (reasoning_text or "").strip()
    final = (final_text or "").strip()
    if reasoning:
        return f"<think>\n{reasoning}\n</think>\n\n{final}"
    return final or (raw_text or "").strip()


def build_task(a):
    """The task object of the CORE run; its training problems are the ones harvested."""
    if a.task == "mathgap":
        from tasks.single_turn.mathgap_task import MathgapTask

        # train = data[:100] depends only on num_train_items: the CORE run's split exactly
        return MathgapTask(num_train_items=100, num_eval_items=0)
    if a.task == "matchstick":
        from tasks.single_turn.matchstick_task import MatchstickTask

        return MatchstickTask(num_train_items=100, num_eval_items=0, mode=a.matchstick_mode)
    if a.task == "countdown":
        from tasks.single_turn.countdown_task import CountdownTask

        # train and eval live in separate frozen files; the mode is validated by the constructor
        return CountdownTask(num_train_items=100, num_eval_items=0, mode="v1-n6mul")
    if a.task == "chess960":
        from tasks.single_turn.chess960_task import Chess960Task

        return Chess960Task(num_train_items=100, num_eval_items=0)
    if a.task == "enigmata":
        from tasks.single_turn.enigmata_task import EnigmataTask

        return EnigmataTask(
            subtask=a.enigmata_task,
            num_train_items=100,
            num_eval_items=0,
            train_file=a.train_file,
            eval_file=a.eval_file,
        )
    if a.task == "mathconstruct":
        from tasks.single_turn.mathconstruct_task import MathConstructTask

        return MathConstructTask(num_train_items=60, num_eval_items=0)
    from tasks.single_turn.crosspl_task import CrossPLTask

    # separate frozen files; the constructor needs both, the harvest uses the training file only
    return CrossPLTask(num_train_items=99, num_eval_items=100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--model-family", required=True, choices=("qwen", "gpt-oss"))
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--source-run", required=True, help="CORE run dir holding checkpoint.json")
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument(
        "--temperature", type=float, required=True, help="sampling temperature (the paper uses 1.0)"
    )
    ap.add_argument(
        "--top-p", type=float, required=True, help="the paper uses 0.95 (Qwen), 1.0 (gpt-oss)"
    )
    ap.add_argument("--target-k", type=int, default=None, help="default: source run's K_train")
    ap.add_argument("--min-usages", type=int, default=None, help="default: source run's min_usages")
    ap.add_argument("--item-limit", type=int, default=None)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--matchstick-mode",
        default="default",
        help="matchstick dataset mode (default|L); must match the source run",
    )
    ap.add_argument("--enigmata-task", default="big_bench_symbolic")
    ap.add_argument("--train-file", default="train.jsonl", help="Enigmata split file of the run")
    ap.add_argument("--eval-file", default="eval.jsonl", help="Enigmata split file of the run")
    ap.add_argument("--dry-run", action="store_true", help="stop after retrieval")
    a = ap.parse_args()
    # paths are made absolute before run_core is imported
    a.source_run, a.out = os.path.abspath(a.source_run), os.path.abspath(a.out)
    # an existing harvest is never written over
    for suffix in (".attempts.jsonl", ".records.jsonl"):
        if os.path.exists(a.out + suffix) and os.path.getsize(a.out + suffix) > 0:
            raise SystemExit(f"{a.out + suffix} already holds rollouts: pass another --out")

    qwen = a.model_family == "qwen"
    # gpt-oss Enigmata rows: no problem text, no parsed prediction, and the final answer as its
    # own field.
    slim_rows = a.task == "enigmata" and not qwen
    if a.task == "crosspl":
        grade_on = "final"
    elif slim_rows:
        grade_on = "final_or_raw"
    else:
        grade_on = "raw"

    # the CORE package (src/) and its runner (run_core.py): L2W_CORE_DIR, default ../core
    core_dir = os.path.abspath(
        os.environ.get(
            "L2W_CORE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core")
        )
    )
    sys.path.insert(0, os.path.join(core_dir, "src"))
    sys.path.insert(0, core_dir)
    import run_core
    from model.embedder import Embedder

    src_cfg_path = os.path.join(a.source_run, "config.json")
    src_ckpt_path = os.path.join(a.source_run, "checkpoint.json")
    cfg = json.load(open(src_cfg_path))["args"]

    if a.task == "enigmata":
        # ---- source-run parity guard ----
        got = (
            cfg.get("task"),
            cfg.get("enigmata_task"),
            cfg.get("enigmata_train_file"),
            cfg.get("enigmata_eval_file"),
        )
        want = ("enigmata", a.enigmata_task, a.train_file, a.eval_file)
        assert got == want, (
            f"source-run config mismatch: (task, enigmata_task, train_file, eval_file) = "
            f"{got!r}, this harvest was asked for {want!r} — wrong run dir"
        )

    # ---- copy the run's checkpoint and config before anything else ----
    outdir = os.path.dirname(a.out) or "."
    os.makedirs(outdir, exist_ok=True)
    frozen_ckpt = os.path.join(outdir, "source_checkpoint.frozen.json")
    shutil.copy2(src_ckpt_path, frozen_ckpt)
    shutil.copy2(src_cfg_path, os.path.join(outdir, "source_config.frozen.json"))
    ck = json.load(open(frozen_ckpt))
    K = a.target_k if a.target_k is not None else int(cfg.get("K_train", 25))
    MU = a.min_usages if a.min_usages is not None else int(cfg.get("min_usages", 0))
    from model.sglang_client import SGLangClient

    def openai_client():
        from openai import OpenAI

        return OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=a.timeout, max_retries=1)

    client = SGLangClient(model=a.model, base_url=a.base_url, client_factory=openai_client)
    # temperature and top-p of this command, and what the client adds to every request (top-k,
    # reasoning effort)
    preset = {"temperature": a.temperature, "top_p": a.top_p, **client.request_settings()}
    prov = {
        "source_run": os.path.abspath(a.source_run),
        "checkpoint_sha256": hashlib.sha256(open(frozen_ckpt, "rb").read()).hexdigest(),
        "checkpoint_rollout": ck.get("rollout"),
        "checkpoint_episode": ck.get("episode"),
        "n_lessons": len(ck.get("memory_lessons", [])),
        "retrieval": {"target_k": K, "min_usages": MU, "deterministic": True, "mark_use": False},
        "preset": preset,
        "max_tokens": a.max_tokens,
        "n_samples": a.n_samples,
        "seed_offset": a.seed_offset,
        "job_id": os.environ.get("L2W_JOB_ID"),
        "model_snapshot": a.model,
        "task": f"enigmata/{a.enigmata_task}" if a.task == "enigmata" else a.task,
        "records_format": RECORDS_FORMAT[a.model_family],
        "grading": GRADING[grade_on],
    }
    json.dump(prov, open(os.path.join(outdir, "PROVENANCE.json"), "w"), indent=1)
    print(
        f"[prov] {prov['n_lessons']} lessons @ rollout {prov['checkpoint_rollout']} "
        f"from {prov['source_run']}",
        flush=True,
    )

    # ---- rebuild the memory exactly as the run does, then load the frozen checkpoint ----
    embedder = Embedder(
        name=cfg["embedding_model"],
        provider=cfg.get("embedding_provider", "auto"),
        device=os.environ.get("CORE_EMBEDDING_DEVICE", "cpu"),
    )
    from memory.localized_ucb import LocalizedEvidenceUCBMemory

    memory = LocalizedEvidenceUCBMemory(
        embed_fn=embedder.encode_lesson,
        max_lessons=cfg["max_lessons"],
        dedupe_threshold=cfg["lesson_duplication_threshold"],
        clip_cosine_sim=True,
        knn_max_z=cfg["knn_max_z"],
        ucb_beta=cfg["ucb_beta"],
        knn_epsilon=cfg.get("knn_epsilon", 0.0),
    )
    memory.use_split_local_utility = False
    memory.leave_parent_problems_out_in_train = bool(cfg.get("leave_parent_problems_out_in_train"))
    run_core.load_checkpoint(checkpoint_path=__import__("pathlib").Path(frozen_ckpt), memory=memory)
    print(f"[mem] loaded {len(memory.lessons)} lessons", flush=True)

    task = build_task(a)
    train = task.load_train_data()
    if a.item_limit:
        train = train[: a.item_limit]

    # per-problem retrieval, once (deterministic)
    contexts = {}
    for it in train:
        prepared = run_core.prepare_problem(
            args=None,
            task=task,
            task_item=it,
            llm=None,
            embedder=embedder,
            memory=None,
            semantic_source=run_core.SEMANTIC_SIM_SOURCE,
            split="train",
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
        contexts[it.task_item_id] = (
            ctx,
            [getattr(l, "lesson_id", None) or getattr(l, "id", None) for l in retrieved],
        )
    n_with = sum(1 for c, _ in contexts.values() if c)
    print(
        f"[retrieval] {n_with}/{len(train)} problems got lesson context "
        f"(mean {sum(len(ids) for _, ids in contexts.values()) / max(1, len(train)):.1f} lessons)",
        flush=True,
    )
    if a.dry_run:
        print("[dry-run] stopping after retrieval — OK", flush=True)
        return

    att_f = open(a.out + ".attempts.jsonl", "w")
    rec_f = open(a.out + ".records.jsonl", "w")
    lock = threading.Lock()
    jobs = [(it, a.seed_offset + s) for it in train for s in range(a.n_samples)]
    print(f"[gen] {len(train)} problems x {a.n_samples} samples = {len(jobs)} gens", flush=True)

    def one(job):
        it, seed = job
        ctx, lesson_ids = contexts[it.task_item_id]
        prompt = task.build_solve_prompt(it.problem, ctx)
        gen = client.generate_structured(
            prompt=prompt,
            max_new_tokens=a.max_tokens,
            temperature=a.temperature,
            top_p=a.top_p,
            seed=seed,
            stream=True,
        )
        final = getattr(gen, "final_text", None)
        if grade_on == "final":
            # grade the final channel alone
            graded_text = final
            if not graded_text:
                raw, reasoning = gen.raw_text or "", gen.reasoning_text or ""
                graded_text = (
                    raw[len(reasoning) :] if reasoning and raw.startswith(reasoning) else raw
                )
        elif grade_on == "final_or_raw":
            graded_text = final if final else gen.raw_text
        else:
            graded_text = gen.raw_text
        pred = task.parse_answer(graded_text)
        graded = bool(task.evaluate(pred, it.all_valid_outputs))  # true correctness, grade only
        # admission: a rollout enters the records file only if it is correct and ended with a stop
        # token. `correct` is the grade alone; `admitted` marks what enters the records file.
        ok = graded and (gen.finish_reason == "stop")

        attempt = {"task_item_id": it.task_item_id}
        if not slim_rows:
            attempt["problem"] = it.problem
        attempt.update({"seed": seed, "correct": graded, "admitted": ok})
        if not slim_rows:
            attempt["prediction"] = pred
        attempt.update({"raw_text": gen.raw_text, "reasoning_text": gen.reasoning_text})
        if slim_rows:
            attempt["final_text"] = final
        attempt.update(
            {
                "finish_reason": gen.finish_reason,
                "chars": len(gen.raw_text or ""),
                "n_lessons": len(lesson_ids),
                "lesson_ids": lesson_ids,
            }
        )

        bare_prompt = task.build_solve_prompt(it.problem, None)
        if qwen:
            record = {
                "messages": [
                    {"role": "user", "content": bare_prompt},
                    {
                        "role": "assistant",
                        "content": build_assistant_target(gen.reasoning_text, final, gen.raw_text),
                    },
                ]
            }
        else:
            record = {
                "bare_prompt": bare_prompt,
                "reasoning_text": gen.reasoning_text,
                "final_text": final,
                "raw_text": gen.raw_text,
            }
        if not slim_rows:
            record.update({"problem": it.problem, "pred": pred})
        record.update(
            {
                "task_item_id": it.task_item_id,
                "seed": seed,
                "lesson_context_used": bool(ctx),
                "lesson_ids": lesson_ids,
            }
        )

        with lock:
            att_f.write(json.dumps(attempt) + "\n")
            att_f.flush()
            if ok:
                rec_f.write(json.dumps(record) + "\n")
                rec_f.flush()
        return graded, ok

    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        results = list(ex.map(one, jobs))
    att_f.close()
    rec_f.close()
    n_correct = sum(g for g, _ in results)
    kept = sum(k for _, k in results)
    probs = {json.loads(l)["task_item_id"] for l in open(a.out + ".records.jsonl")}
    print(
        f"[done] {n_correct}/{len(jobs)} correct ({100 * n_correct / max(1, len(jobs)):.1f}%); "
        f"{kept} admitted (finish=stop); coverage {len(probs)}/{len(train)} problems",
        flush=True,
    )
    json.dump(
        {"total": len(jobs), "correct": n_correct, "admitted": kept, "coverage": len(probs)},
        open(a.out + ".stats.json", "w"),
    )


if __name__ == "__main__":
    main()
