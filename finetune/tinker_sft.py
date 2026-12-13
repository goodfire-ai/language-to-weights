#!/usr/bin/env python3
"""LoRA fine-tuning of gpt-oss-120b on Tinker from a pool's train_tinker.jsonl.

Recipe (configs/protocol.json, sft block): 200 optimizer updates x batch 16, constant learning rate,
no warmup, no weight decay (Tinker's Adam defaults), loss on the assistant message including the
stop token, LoRA rank from the protocol or the command line (Tinker coverage: attention + MLP/MoE +
unembedding). Rows come from the pool builder's train_tinker.jsonl (thinking/text parts); rows whose
rendered length exceeds the model's context window are dropped and counted, never truncated.

A real run calls the Tinker service (paid, remote) and needs L2W_TINKER_GO=1 in the environment;
dry_run=True renders, filters and writes the run manifest only.

  python tinker_sft.py run_name=sft_oss_mathgap_seed1 task=mathgap model_key=oss120b arm=guided \
      learning_rate=3e-5 seed=1234 rows_file=<pool>/guided/train_tinker.jsonl dry_run=True
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata as md
import json
import os
import sys
import time
from pathlib import Path

import chz

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "src"))
from l2w.protocol import load_protocol, model_settings, protocol_digest  # noqa: E402
from l2w.tinker_env import DEFAULT_PROTOCOL  # noqa: E402

RUNS_ROOT = Path(os.environ.get("L2W_TINKER_RUNS_DIR", "runs/tinker_sft"))
POOLS = Path(os.environ.get("L2W_POOLS_DIR", "pools"))


@chz.chz
class CLI:
    run_name: str
    task: str
    model_key: str
    arm: str  # guided | bare
    learning_rate: float
    lora_rank: int | None = None
    max_steps: int = 200
    batch_size: int = 16
    save_every: int = 50
    seed: int = 1234
    # intermediate-checkpoint retention; None = indefinite
    checkpoint_ttl_seconds: int | None = None
    rows_file: str | None = None  # default: pools/<model>_<task>/<arm>/train_tinker.jsonl
    # start from a Tinker checkpoint instead of the base model (the same LoRA rank is
    # required by Tinker)
    load_checkpoint_path: str | None = None
    dry_run: bool = False
    protocol_path: str = str(DEFAULT_PROTOCOL)
    base_url: str | None = None


async def cli_main(c: CLI) -> None:
    from tinker_cookbook import renderers
    from tinker_cookbook.renderers.base import TrainOnWhat
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    protocol = load_protocol(Path(c.protocol_path))
    sft = protocol["sft"]
    if (c.batch_size, c.max_steps) != (sft["batch_size"], sft["updates_per_round"]):
        raise SystemExit("batch/update count differs from the protocol SFT recipe")
    settings = model_settings(protocol, c.model_key)
    rank = c.lora_rank or protocol["adapter"]["rank"]
    rows_file = (
        Path(c.rows_file)
        if c.rows_file
        else POOLS / f"{c.model_key}_{c.task}" / c.arm / "train_tinker.jsonl"
    )
    run_dir = RUNS_ROOT / c.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    tokenizer = get_tokenizer(settings["model_id"])
    renderer = renderers.get_renderer(settings["renderer"], tokenizer=tokenizer)
    window = settings["context_window_tokens"]
    kept, dropped, lengths, sup = [], 0, [], []
    for line in open(rows_file):
        if not line.strip():
            continue
        row = json.loads(line)
        model_input, weights = renderer.build_supervised_example(
            row["messages"], train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
        )
        n = model_input.length
        if n > window:
            dropped += 1
            continue
        kept.append(row)
        lengths.append(n)
        sup.append(int(weights.sum().item()))
    filtered = run_dir / "train_rows.jsonl"

    def _uniform_parts(messages):
        # the pools store user turns as a string and assistant turns as a list of
        # {thinking|text} parts. Every message is written with one parts schema
        # {type,text,thinking}, which the cookbook's dataset loader needs; the rendered tokens are
        # the same.
        out = []
        for m in messages:
            c = m["content"]
            parts = (
                [{"type": "text", "text": c, "thinking": None}]
                if isinstance(c, str)
                else [
                    {"type": p["type"], "text": p.get("text"), "thinking": p.get("thinking")}
                    for p in c
                ]
            )
            out.append({"role": m["role"], "content": parts})
        return out

    with filtered.open("w") as f:
        for row in kept:
            f.write(
                json.dumps({**row, "messages": _uniform_parts(row["messages"])}, ensure_ascii=False)
                + "\n"
            )
    # Everything in this table is passed to the training config below; weight decay is the SDK's
    # default.
    optimizer = {
        "learning_rate": c.learning_rate,
        "schedule": sft["within_round_schedule"],
        "adam": {"beta1": sft["beta1"], "beta2": sft["beta2"], "eps": sft["epsilon"]},
    }
    manifest = {
        "run_name": c.run_name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_digest": protocol_digest(protocol),
        "task": c.task,
        "model_key": c.model_key,
        "arm": c.arm,
        "model_id": settings["model_id"],
        "renderer": settings["renderer"],
        "lora": {"rank": rank, "train_attn": True, "train_mlp": True, "train_unembed": True},
        "optimizer": optimizer,
        "steps": {
            "max_steps": c.max_steps,
            "batch_size": c.batch_size,
            "sequence_presentations": c.max_steps * c.batch_size,
            "epochs_at_max_steps": round(c.max_steps * c.batch_size / max(1, len(kept)), 3),
        },
        "data": {
            "source_rows_file": str(rows_file),
            "source_sha256": hashlib.sha256(rows_file.read_bytes()).hexdigest(),
            "rows_kept": len(kept),
            "rows_dropped_over_window": dropped,
            "context_window_tokens": window,
            "tokens": {
                "total": sum(lengths),
                "mean": (sum(lengths) / len(lengths)) if lengths else None,
                "max": max(lengths) if lengths else None,
            },
            "supervised_tokens_total": sum(sup),
            "loss": "last (only) assistant message incl. stop token, generation-prompt prefix (e.g. <think> prefill) masked like the local converters; token-mean per example",
        },
        "seed": c.seed,
        "save_every": c.save_every,
        "checkpoint_ttl_seconds": c.checkpoint_ttl_seconds,
        "init": {"load_checkpoint_path": c.load_checkpoint_path or "base_model"},
        "versions": {p: md.version(p) for p in ("tinker", "tinker-cookbook")},
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(
        json.dumps(
            {k: manifest[k] for k in ("run_name", "model_id", "renderer", "lora", "steps", "data")},
            indent=1,
        ),
        flush=True,
    )
    if c.dry_run:
        print("[dry-run] no Tinker calls made", flush=True)
        return
    if os.environ.get("L2W_TINKER_GO") != "1":
        raise SystemExit(
            "LOCKED: a real Tinker fine-tuning run needs L2W_TINKER_GO=1 in the environment"
        )
    from tinker_cookbook import cli_utils
    from tinker_cookbook.supervised.data import FromConversationFileBuilder
    from tinker_cookbook.supervised.train import Config, main
    from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

    builder = FromConversationFileBuilder(
        common_config=ChatDatasetBuilderCommonConfig(
            model_name_for_tokenizer=settings["model_id"],
            renderer_name=settings["renderer"],
            max_length=None,
            batch_size=c.batch_size,
            train_on_what="last_assistant_message",
        ),
        file_path=str(filtered),
        test_size=0,
        shuffle_seed=c.seed,
    )
    config = Config(
        log_path=str(run_dir),
        model_name=settings["model_id"],
        recipe_name="l2w_sft",
        renderer_name=settings["renderer"],
        dataset_builder=builder,
        learning_rate=optimizer["learning_rate"],
        lr_schedule=optimizer["schedule"],
        adam_beta1=optimizer["adam"]["beta1"],
        adam_beta2=optimizer["adam"]["beta2"],
        adam_eps=optimizer["adam"]["eps"],
        num_epochs=10_000,
        lora_rank=rank,
        save_every=c.save_every,
        ttl_seconds=c.checkpoint_ttl_seconds,
        eval_every=0,
        infrequent_eval_every=0,
        max_steps=c.max_steps,
        base_url=c.base_url,
        load_checkpoint_path=c.load_checkpoint_path,
    )
    cli_utils.check_log_dir(str(run_dir), behavior_if_exists="resume")
    await main(config)


if __name__ == "__main__":
    asyncio.run(cli_main(chz.entrypoint(CLI)))
