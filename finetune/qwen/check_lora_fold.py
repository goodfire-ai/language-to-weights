#!/usr/bin/env python3
"""Did the torch_dist->HF conversion FOLD the LoRA adapters into the weights?

Compares a sample of tensors of a converted HF checkpoint with the base bf16 snapshot
(safetensors, CPU, no model load): the projection weights of a few layers, which the fold changes,
and one layer norm per probed layer, the embeddings, the final norm and the output head, which it
leaves alone. It prints the largest absolute difference of each and a verdict line, and exits with
status 1 when none of the probed projection weights differs from the base.
Usage: check_lora_fold.py <base_hf_dir> <converted_hf_dir> [--layers 0,31,63]
"""

import argparse
import json
import os
import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("conv")
ap.add_argument("--layers", default="0,31,63")
a = ap.parse_args()


def index(d):
    p = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(p):
        return json.load(open(p))["weight_map"]
    files = [f for f in os.listdir(d) if f.endswith(".safetensors")]
    wm = {}
    for f in files:
        with safe_open(os.path.join(d, f), "pt") as sf:
            for k in sf.keys():
                wm[k] = f
    return wm


def get(d, wm, key):
    with safe_open(os.path.join(d, wm[key]), "pt") as sf:
        return sf.get_tensor(key).float()


wb, wc = index(a.base), index(a.conv)
print(
    f"base tensors {len(wb)}, converted tensors {len(wc)}, missing in converted: {len(set(wb) - set(wc))}, extra: {len(set(wc) - set(wb))}"
)
extra = sorted(set(wc) - set(wb))[:5]
print("extra sample:", extra)
targets = [
    "self_attn.q_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.down_proj.weight",
    "linear_attn.in_proj_qkvz.weight",
    "linear_attn.out_proj.weight",
    "input_layernorm.weight",
]
changed, same, report = 0, 0, []
for L in [int(x) for x in a.layers.split(",")]:
    for t in targets:
        cands = [k for k in wb if f".layers.{L}." in k and k.endswith(t)]
        for k in cands:
            if k not in wc:
                report.append((k, "MISSING"))
                continue
            d = (get(a.conv, wc, k) - get(a.base, wb, k)).abs().max().item()
            report.append((k, d))
            if t != "input_layernorm.weight":  # a control: the fold does not touch it
                changed += d > 0
                same += d == 0
for k in [
    k for k in wb if "embed_tokens" in k or k.endswith("model.norm.weight") or "lm_head" in k
]:
    if k in wc:
        d = (get(a.conv, wc, k) - get(a.base, wb, k)).abs().max().item()
        report.append((k, d))
for k, d in report:
    print(f"  {d if isinstance(d, str) else f'{d:.3e}':>12}  {k}")
print(f"\nchanged tensors among probed layer projections: {changed}, unchanged: {same}")
print(
    "VERDICT:",
    "adapters FOLDED (targeted weights differ from base)"
    if changed
    else "NO FOLD DETECTED (converted == base on probed tensors)",
)
raise SystemExit(0 if changed else 1)
