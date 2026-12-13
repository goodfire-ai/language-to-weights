#!/usr/bin/env python3
"""Fold Megatron-Bridge LoRA adapters into the base weights, then run the standard torch_dist
-> HF conversion.

Megatron-Bridge's LoRA (megatron.bridge.peft.lora.LoRA) wraps each targeted linear with a
ParallelLinearAdapter:
adapter.linear_in [dim, in], adapter.linear_out [out, dim], forward = linear_out(linear_in(x)) *
(alpha / dim). Merged weight = W + (alpha / dim) * (W_out @ W_in), computed in fp32 on the fully
gathered torch_dist state dict; adapter keys are dropped; then the converter's unmodified save path
writes the HF checkpoint.

Requires the open-source `miles` package and its tools/convert_torch_dist_to_hf.py module (put that
tools/ directory on PYTHONPATH or point L2W_TORCH_DIST_TOOLS at it), plus the Megatron-LM /
Megatron-Bridge install the checkpoint was written with. Writes <output-dir>/LORA_FOLD.json with
per-module fold statistics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.distributed.checkpoint as dist_cp

sys.path.insert(0, os.environ.get("L2W_TORCH_DIST_TOOLS", "tools"))
# (the `miles` repository's tools/convert_torch_dist_to_hf.py, unmodified)
import convert_torch_dist_to_hf as base  # noqa: E402

try:  # `load_hf_config` is at one of two module paths, depending on the `miles` version
    from miles.utils.hf_utils.config import load_hf_config  # noqa: E402
except ImportError:
    from miles.utils.hf_config import load_hf_config  # noqa: E402

IN_SUFFIX = ".adapter.linear_in.weight"
OUT_SUFFIX = ".adapter.linear_out.weight"


def fold_lora(state_dict: dict, scaling: float, rank: int) -> dict:
    stats = {
        "scaling": scaling,
        "rank": rank,
        "modules": 0,
        "max_abs_delta": 0.0,
        "per_module": {},
        "dropped_adapter_keys": 0,
    }
    for k_in in [k for k in state_dict if k.endswith(IN_SUFFIX)]:
        stem = k_in[: -len(IN_SUFFIX)]
        k_out, k_w = stem + OUT_SUFFIX, stem + ".weight"
        if k_out not in state_dict or k_w not in state_dict:
            raise KeyError(
                f"incomplete adapter/base triple for {stem}: out={k_out in state_dict} base={k_w in state_dict}"
            )
        a, b, w = state_dict[k_in], state_dict[k_out], state_dict[k_w]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(
                f"unexpected adapter shapes for {stem}: A {tuple(a.shape)} B {tuple(b.shape)} rank {rank}"
            )
        if tuple(w.shape) != (b.shape[0], a.shape[1]):
            raise ValueError(
                f"adapter/base shape mismatch for {stem}: W {tuple(w.shape)} vs B@A {(b.shape[0], a.shape[1])}"
            )
        delta = (b.float() @ a.float()) * scaling
        state_dict[k_w] = (w.float() + delta).to(w.dtype)
        md = float(delta.abs().max())
        stats["per_module"][stem] = {"shape": list(w.shape), "max_abs_delta": md}
        stats["max_abs_delta"] = max(stats["max_abs_delta"], md)
        stats["modules"] += 1
        del state_dict[k_in], state_dict[k_out]
        stats["dropped_adapter_keys"] += 2
    leftovers = [k for k in state_dict if ".adapter." in k]
    if leftovers:
        raise KeyError(f"{len(leftovers)} adapter keys left after folding, e.g. {leftovers[:3]}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--origin-hf-dir", required=True)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--chunk-size", type=int, default=5 * 1024**3)
    ap.add_argument("--vocab-size", type=int, default=None)
    a = ap.parse_args()
    if os.path.exists(a.output_dir) and not a.force:
        raise SystemExit(f"{a.output_dir} exists; use --force")
    model_name = a.model_name or type(load_hf_config(a.origin_hf_dir)).__name__.lower()
    t = time.time()
    megatron_args = torch.load(os.path.join(a.input_dir, "common.pt"), weights_only=False)["args"]
    rank, alpha = (
        int(getattr(megatron_args, "lora_rank", 0) or 0),
        getattr(megatron_args, "lora_alpha", None),
    )
    if not rank or alpha is None:
        raise SystemExit(
            f"checkpoint args carry no LoRA config (lora_rank={rank}, lora_alpha={alpha}); use the plain converter"
        )
    state_dict: dict = {}
    dist_cp.state_dict_loader._load_state_dict(
        state_dict,
        storage_reader=base.WrappedStorageReader(a.input_dir),
        planner=base.EmptyStateDictLoadPlanner(),
        no_dist=True,
    )
    print(
        f"loaded {len(state_dict)} tensors in {time.time() - t:.1f}s; folding LoRA rank={rank} alpha={alpha} "
        f"targets={getattr(megatron_args, 'target_modules', None)}",
        flush=True,
    )
    stats = fold_lora(state_dict, float(alpha) / float(rank), rank)
    print(
        f"folded {stats['modules']} modules (dropped {stats['dropped_adapter_keys']} adapter keys); max |delta| {stats['max_abs_delta']:.3e}",
        flush=True,
    )
    base.save_tensors(
        megatron_args, model_name, state_dict, a.output_dir, a.chunk_size, a.vocab_size
    )
    base.copy_assets(a.origin_hf_dir, a.output_dir)
    stats["input_dir"], stats["origin_hf_dir"], stats["model_name"] = (
        a.input_dir,
        a.origin_hf_dir,
        model_name,
    )
    stats["lora_args"] = {
        k: getattr(megatron_args, k, None)
        for k in ("lora_rank", "lora_alpha", "lora_dropout", "target_modules", "lora_type")
    }
    json.dump(stats, open(os.path.join(a.output_dir, "LORA_FOLD.json"), "w"), indent=1)
    print("LORA FOLD + CONVERT DONE", flush=True)


if __name__ == "__main__":
    main()
