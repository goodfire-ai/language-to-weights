#!/usr/bin/env python3
"""avg@n evaluation of a Tinker checkpoint (or the base model) on a frozen split.

Frozen held-out split (dev), score_completion (reasoning+final; final only for CrossPL), protocol
sampling / effort / context rule (allowance = min(cap, window - longest rendered prompt - 64), or an
explicit --max-tokens), every sample written to --out. The paper's bare avg@16 evaluation of a
fine-tuned gpt-oss-120b checkpoint is two runs of this script with --n 8.

Calls the Tinker service (paid, remote): needs L2W_TINKER_GO=1. --dry-run prints the plan only.

  python eval_tinker.py --task matchstick --model-key oss120b --n 8 \
      [--model-path tinker://.../sampler_weights/final] [--lesson-block-file F] \
      --out evals/<name>.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "src"))
from l2w.environments import score_completion  # noqa: E402
from tinker_cookbook.exceptions import RendererError  # noqa: E402
from l2w.tinker_env import resolve_plan, split_reasoning_final  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--task",
        required=True,
        choices=[
            "matchstick",
            "mathgap",
            "countdown",
            "chess960",
            "enigmata_big_bench_symbolic",
            "mathconstruct",
            "crosspl",
        ],
    )
    ap.add_argument("--model-key", required=True, choices=["oss120b", "qwen27b"])
    ap.add_argument(
        "--model-path", default=None, help="tinker:// sampler_weights path; omit = base model"
    )
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="output-token allowance (default: from the protocol)",
    )
    ap.add_argument("--lesson-block-file", default=None)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N problems")
    # dev (default) = the held-out evaluation; train = the same sampler, allowance and grader on the
    # training problems
    ap.add_argument("--split", default="dev", choices=["dev", "train"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    lesson_block = Path(a.lesson_block_file).read_text() if a.lesson_block_file else None
    plan = resolve_plan(task=a.task, model_key=a.model_key, lesson_block=lesson_block)
    allowance = a.max_tokens or plan["allowance"]
    rows = plan["splits"][a.split][: a.limit] if a.limit else plan["splits"][a.split]
    s = plan["settings"]
    header = {
        "task": a.task,
        "model_key": a.model_key,
        "model_id": s["model_id"],
        "model_path": a.model_path or "base",
        "split": a.split,
        "renderer": plan["audit"]["renderer"],
        "n": a.n,
        "problems": len(rows),
        "allowance": allowance,
        "sampling": plan["audit"]["sampling"],
        "prompt_variant": plan["audit"]["prompt_variant"],
        "lesson_block_sha256": plan["audit"]["lesson_block_sha256"],
    }
    print(json.dumps(header, indent=1), flush=True)
    if a.dry_run:
        return
    if os.environ.get("L2W_TINKER_GO") != "1":
        raise SystemExit(
            "LOCKED: a real Tinker evaluation needs L2W_TINKER_GO=1 in the environment"
        )
    import asyncio
    import tinker

    renderer = plan["renderer"]
    sc = tinker.ServiceClient()
    client = sc.create_sampling_client(
        model_path=a.model_path, base_model=None if a.model_path else s["model_id"]
    )
    sp = tinker.SamplingParams(
        max_tokens=allowance,
        temperature=s["temperature"],
        top_p=s["top_p"],
        top_k=s["top_k"],
        stop=renderer.get_stop_sequences(),
    )
    futs = [
        (
            r,
            client.sample(
                prompt=renderer.build_generation_prompt(
                    [{"role": "user", "content": r["prompt_text"]}]
                ),
                num_samples=a.n,
                sampling_params=sp,
            ),
        )
        for r in rows
    ]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    per_problem, n_samples, n_correct, n_clean, tok_total, n_renderer_errors = [], 0, 0, 0, 0, 0
    t0 = time.time()
    with open(a.out, "a") as f:
        for r, fut in futs:
            resp = fut.result()
            k = 0
            for seq in resp.sequences:
                try:
                    message, termination = renderer.parse_response(seq.tokens)
                    reasoning, final = split_reasoning_final(message)
                    term_s, clean = str(termination), bool(termination.is_clean)
                except RendererError as e:
                    # a sample the renderer cannot parse is graded wrong and kept as raw text
                    tok = getattr(renderer, "tokenizer", None)
                    reasoning = (
                        tok.decode(seq.tokens)
                        if tok is not None
                        else f"<undecoded {len(seq.tokens)} tokens>"
                    )
                    final, term_s, clean = "", f"renderer_error: {str(e)[:120]}", False
                    n_renderer_errors += 1
                try:
                    scored = asyncio.run(
                        score_completion(r["task"], reasoning=reasoning, final=final)
                    )
                    pred, rew, ok = scored.prediction, scored.reward, bool(scored.is_correct)
                except Exception as e:  # noqa: BLE001
                    # grader failure on a malformed sample -> wrong, recorded
                    pred, rew, ok = None, 0.0, False
                    term_s += f" | grader_error: {str(e)[:80]}"
                rec = {
                    **{k2: v for k2, v in header.items() if k2 != "sampling"},
                    "task_item_id": r["task_item_id"],
                    "prompt": r["prompt_text"],
                    "prompt_tokens": r["prompt_tokens"],
                    "reasoning": reasoning,
                    "final": final,
                    "graded_text": "reasoning+final",
                    "response_tokens": len(seq.tokens),
                    "prediction": pred,
                    "reward": rew,
                    "correct": ok,
                    "termination": term_s,
                    "clean": clean,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                k += int(ok)
                n_samples += 1
                n_correct += int(ok)
                n_clean += int(clean)
                tok_total += len(seq.tokens)
            per_problem.append((r["task_item_id"], k, len(resp.sequences)))
    acc = n_correct / max(n_samples, 1)
    summary = {
        **header,
        "samples": n_samples,
        "avg_acc": round(acc, 4),
        "finished_frac": round(n_clean / max(n_samples, 1), 4),
        "mean_tokens": round(tok_total / max(n_samples, 1)),
        "wall_s": round(time.time() - t0),
        "renderer_errors": n_renderer_errors,
        "per_problem": per_problem,
    }
    json.dump(summary, open(a.out + ".summary.json", "w"), indent=1)
    print(
        f"[eval] avg@{a.n} = {acc:.4f} finished={summary['finished_frac']:.3f} mean_tokens={summary['mean_tokens']} ({n_samples} samples)",
        flush=True,
    )


if __name__ == "__main__":
    main()
