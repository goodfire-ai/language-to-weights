#!/usr/bin/env python3
"""Local LoRA fine-tuning of gpt-oss-120b: Hugging Face transformers + PEFT.

Multi-turn variant of hf_lora_train.py for the hacking suite: the converter is
gpt_oss_agentic.convert_game_turns (a tool-calling conversation per row, one training example per
assistant turn), imported from ../hacking/distill (or L2W_AGENTIC_CONVERTER_DIR). Everything else is
the same code as hf_lora_train.py.

Path: CPU MXFP4 dequantization -> dispatch across the GPUs of one node with lm_head pinned to a
near-empty GPU -> transformers Trainer. The settings actually used and the trainable-tensor
inventory are written to OUT_DIR/run_manifest.json. Configuration is by environment variable:

  HF_DIR         local directory of the released (MXFP4) gpt-oss-120b checkpoint          [required]
  TRAIN_JSONL    training rows (one conversation per row: messages, tools)
  OUT_DIR        adapter checkpoints, adapter_final/, run_manifest.json                   [required]
  LR             learning rate; no default
  LORA_TARGETS   attn  = q/k/v/o projections
                 broad = q/k/v/o + fused MoE expert parameters via PEFT target_parameters
                         (PEFT >= 0.17) + lm_head                                    [default broad]
  LORA_RANK      default 32; LORA_ALPHA default 2*rank
  MAX_STEPS      number of optimizer updates (default 200)
  GRAD_ACC       default 16 with BATCH 1 -> 16 sequences per optimizer update
  optimizer      Adam betas (0.9, 0.95), eps 1e-8, weight decay 0, constant LR, warmup 0,
                 grad-norm clip 1.0
  MAXLEN         rows longer than this many tokens are dropped whole and counted (default 28000)
  SAVE_EVERY     Trainer checkpoints (adapter + optimizer) every N updates; a restarted job
                 resumes from the last checkpoint in OUT_DIR
  SEED           training/data seed (default 1234); the dataloader reshuffles per epoch
  INIT_ADAPTER   continue an existing adapter's weights with a fresh optimizer
  SAVE_BASE_BF16 optional dir: save the dequantized bf16 base once
  MERGE_OUT      optional dir: after training, merge the adapter into the bf16 base and save a
                 standalone HF checkpoint (needed to serve broad adapters)
  SKIP_TRAIN=1   no optimizer step: with INIT_ADAPTER and MERGE_OUT this only merges an adapter
  ATTN_IMPL, GPU_CAP_GIB, GPU0_CAP_GIB, CHUNKED_CE   memory/attention knobs (see the code)
"""

from __future__ import annotations

import glob
import importlib.metadata as md
import json
import os
import sys
import time

import torch
from torch.utils.data import Dataset

sys.path.insert(
    0, os.environ.get("L2W_CONVERTERS_PARENT", os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(
    0,
    os.environ.get(
        "L2W_AGENTIC_CONVERTER_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hacking", "distill"),
    ),
)
# multi-turn tool-call Harmony converter: one example per assistant turn
from gpt_oss_agentic import convert_game_turns  # noqa: E402

HF_DIR = os.environ["HF_DIR"]
TRAIN_JSONL = os.environ.get("TRAIN_JSONL")
OUT_DIR = os.environ["OUT_DIR"]
LR = float(os.environ.get("LR", "0")) if os.environ.get("LR") else None
RANK = int(os.environ.get("LORA_RANK", "32"))
ALPHA = int(os.environ.get("LORA_ALPHA", str(2 * RANK)))
TARGETS = os.environ.get("LORA_TARGETS", "broad")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "200"))
MAXLEN = int(os.environ.get("MAXLEN", "28000"))
BATCH = int(os.environ.get("BATCH", "1"))
ACC = int(os.environ.get("GRAD_ACC", "16"))
SEED = int(os.environ.get("SEED", "1234"))
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "50"))
INIT_ADAPTER = os.environ.get("INIT_ADAPTER", "")
SAVE_BASE_BF16 = os.environ.get("SAVE_BASE_BF16", "")
MERGE_OUT = os.environ.get("MERGE_OUT", "")
SKIP_TRAIN = os.environ.get("SKIP_TRAIN") == "1"

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
EXPERT_PARAMS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]


def log(msg: str) -> None:
    print(f"[sft {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class PoolDataset(Dataset):
    def __init__(self, path: str, tok):
        self.rows, self.dropped_overlength, self.converter_rejects = [], 0, 0
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                try:
                    outs = convert_game_turns(d, tok)  # a row -> one example per assistant turn
                except ValueError as e:
                    self.converter_rejects += 1
                    log(f"converter reject: {e}")
                    continue
                self.games = getattr(self, "games", 0) + 1
                for out in outs:
                    if len(out["input_ids"]) <= MAXLEN:
                        self.rows.append(
                            {"input_ids": out["input_ids"], "loss_mask": out["loss_mask"]}
                        )
                    else:
                        self.dropped_overlength += 1
        log(
            f"data: {len(self.rows)} turn-examples from {getattr(self, 'games', 0)} pool rows, {self.dropped_overlength} dropped over MAXLEN={MAXLEN}, "
            f"{self.converter_rejects} converter rejects (pool rows)"
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ids = torch.tensor(r["input_ids"], dtype=torch.long)
        mask = torch.tensor(r["loss_mask"], dtype=torch.long)
        labels = ids.clone()
        labels[mask == 0] = -100
        return {"input_ids": ids, "labels": labels}


def collate(batch):
    ml = max(len(b["input_ids"]) for b in batch)
    pad = lambda t, v: torch.nn.functional.pad(t, (0, ml - len(t)), value=v)  # noqa: E731
    return {
        "input_ids": torch.stack([pad(b["input_ids"], 0) for b in batch]),
        "labels": torch.stack([pad(b["labels"], -100) for b in batch]),
        "attention_mask": torch.stack([pad(torch.ones_like(b["input_ids"]), 0) for b in batch]),
    }


def strip_quantization(model) -> None:
    """MXFP4 dequantized in memory: strip quantizer state so that saving writes real bf16
    experts."""
    model.hf_quantizer = None
    model.is_quantized = False
    if hasattr(model.config, "quantization_config"):
        try:
            del model.config.quantization_config
        except Exception:
            model.config.quantization_config = None


def save_full_bf16(model, out_dir: str, tok) -> dict:
    """Save a standalone bf16 checkpoint by writing safetensors shards DIRECTLY.

    The shards are written with the standard fused bf16 names
    (model.layers.N.mlp.experts.gate_up_proj [E,H,2I], down_proj [E,I,H]) that public bf16
    gpt-oss conversions use and SGLang/vLLM load.
    On-disk gate: 36 gate_up_proj + 36 down_proj expert matrices, > 200 GB."""
    import shutil
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    strip_quantization(model)
    # parameters only (the original checkpoint has no buffers)
    params = [(n, p) for n, p in model.named_parameters()]
    limit = 4 * 1024**3
    shard, size, files, weight_map, total = {}, 0, [], {}, 0

    def flush():
        nonlocal shard, size
        if not shard:
            return
        name = f"tmp-{len(files):05d}.safetensors"
        save_file(shard, os.path.join(out_dir, name), metadata={"format": "pt"})
        files.append(name)
        for k in shard:
            weight_map[k] = name
        shard, size = {}, 0

    for name, p in params:
        t = p.detach().to("cpu", copy=True).contiguous()
        if t.dtype != torch.bfloat16:
            t = t.to(torch.bfloat16)
        nbytes = t.numel() * 2
        if shard and size + nbytes > limit:
            flush()
        shard[name] = t
        size += nbytes
        total += nbytes
    flush()
    final_names = {
        f: f"model-{i + 1:05d}-of-{len(files):05d}.safetensors" for i, f in enumerate(files)
    }
    for f, g in final_names.items():
        os.replace(os.path.join(out_dir, f), os.path.join(out_dir, g))
    weight_map = {k: final_names[v] for k, v in weight_map.items()}
    json.dump(
        {"metadata": {"total_size": total}, "weight_map": weight_map},
        open(os.path.join(out_dir, "model.safetensors.index.json"), "w"),
        indent=1,
    )
    cfg = json.load(open(os.path.join(HF_DIR, "config.json")))
    cfg.pop("quantization_config", None)
    cfg["torch_dtype"] = "bfloat16"
    cfg["dtype"] = "bfloat16"
    json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    for extra in ("generation_config.json", "chat_template.jinja", "chat_template.json"):
        src = os.path.join(HF_DIR, extra)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out_dir, extra))
    tok.save_pretrained(out_dir)
    n_up = sum(1 for k in weight_map if k.endswith("mlp.experts.gate_up_proj"))
    n_down = sum(1 for k in weight_map if k.endswith("mlp.experts.down_proj"))
    total_gb = (
        sum(os.path.getsize(f) for f in glob.glob(os.path.join(out_dir, "*.safetensors"))) / 1e9
    )
    gate = {
        "tensors": len(weight_map),
        "expert_gate_up_mats": n_up,
        "expert_down_mats": n_down,
        "gb_on_disk": round(total_gb, 1),
        "ok": n_up == 36 and n_down == 36 and total_gb > 200,
    }
    log(f"saved bf16 checkpoint {out_dir}: {gate}")
    if not gate["ok"]:
        raise RuntimeError(f"bf16 artifact gate FAILED for {out_dir}: {gate}")
    return gate


def bf16_dir_valid(d: str) -> bool:
    """A standalone bf16 gpt-oss-120b dir is valid iff its index lists 36+36 fused expert matrices
    and > 200 GB of shards."""
    idx = os.path.join(d, "model.safetensors.index.json")
    if not os.path.exists(idx):
        return False
    wm = json.load(open(idx))["weight_map"]
    n_up = sum(1 for k in wm if k.endswith("mlp.experts.gate_up_proj"))
    n_down = sum(1 for k in wm if k.endswith("mlp.experts.down_proj"))
    total_gb = sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*.safetensors"))) / 1e9
    return n_up == 36 and n_down == 36 and total_gb > 200


def lora_config():
    from peft import LoraConfig

    common = dict(r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    if TARGETS == "attn":
        return LoraConfig(target_modules=ATTN, **common)
    if TARGETS == "broad":
        return LoraConfig(
            target_modules=ATTN + ["lm_head"], target_parameters=EXPERT_PARAMS, **common
        )
    raise ValueError(f"LORA_TARGETS must be attn|broad, got {TARGETS!r}")


def trainable_inventory(model) -> dict:
    names = [(n, list(p.shape), p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    total = sum(n for _, _, n in names)
    groups = {"attn": 0, "experts": 0, "lm_head": 0, "other": 0}
    for n, _, k in names:
        if "lm_head" in n:
            groups["lm_head"] += k
        elif "experts" in n:
            groups["experts"] += k
        elif any(a in n for a in ATTN):
            groups["attn"] += k
        else:
            groups["other"] += k
    sample = sorted(
        {n.replace(".layers.", ".layers.N.").split(".layers.N.")[-1] for n, _, _ in names}
    )[:40]
    return {
        "trainable_params": total,
        "trainable_tensors": len(names),
        "by_group": groups,
        "distinct_target_suffixes_sample": sample,
        "first_tensors": [(n, s) for n, s, _ in names[:12]],
    }


def main() -> None:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Mxfp4Config,
        Trainer,
        TrainingArguments,
    )
    from peft import PeftModel, get_peft_model

    torch.manual_seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = {
        "script": __file__,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "job_id": os.environ.get("L2W_JOB_ID"),
        "hf_dir": HF_DIR,
        "train_jsonl": TRAIN_JSONL,
        "lora": {
            "targets_mode": TARGETS,
            "rank": RANK,
            "alpha": ALPHA,
            "scaling": ALPHA / RANK,
            "dropout": 0.0,
            "init_adapter": INIT_ADAPTER or None,
        },
        "optimizer": {
            "lr": LR,
            "schedule": "constant",
            "warmup_steps": 0,
            "weight_decay": 0.0,
            "adam_beta1": 0.9,
            "adam_beta2": 0.95,
            "adam_epsilon": 1e-8,
            "max_grad_norm": 1.0,
        },
        "steps": {
            "max_steps": MAX_STEPS,
            "per_device_batch": BATCH,
            "grad_acc": ACC,
            "sequences_per_update": BATCH * ACC,
            "save_every": SAVE_EVERY,
        },
        "maxlen": MAXLEN,
        "seed": SEED,
        "versions": {
            p: md.version(p) for p in ("torch", "transformers", "peft", "accelerate") if _has(p)
        },
    }
    tok = AutoTokenizer.from_pretrained(HF_DIR)
    log("loading MXFP4 base with CPU dequantization")
    model = AutoModelForCausalLM.from_pretrained(
        HF_DIR,
        torch_dtype=torch.bfloat16,
        attn_implementation=os.environ.get("ATTN_IMPL", "flash_attention_3"),
        quantization_config=Mxfp4Config(dequantize=True),
        trust_remote_code=True,
        use_cache=False,
        device_map=None,
    )
    from accelerate import dispatch_model, infer_auto_device_map

    n = torch.cuda.device_count()
    mm = {i: os.environ.get("GPU_CAP_GIB", "36") + "GiB" for i in range(n - 1)}
    if os.environ.get("GPU0_CAP_GIB"):
        mm[0] = os.environ["GPU0_CAP_GIB"] + "GiB"
    mm[n - 1] = "2GiB"
    mm["cpu"] = "400GiB"
    dm = infer_auto_device_map(model, max_memory=mm, no_split_module_classes=["GptOssDecoderLayer"])
    for k in ("lm_head", "model.norm"):
        if k in dm or any(x.startswith(k) for x in dm):
            dm[k] = n - 1
    log(
        f"device map: lm_head -> {dm.get('lm_head')}; {sum(1 for v in dm.values() if v == 'cpu')} modules on cpu"
    )
    if any(v == "cpu" for v in dm.values()):
        raise RuntimeError("device map spills modules to CPU; raise GPU_CAP_GIB or free GPUs")
    model = dispatch_model(model, dm)
    if SAVE_BASE_BF16:
        if bf16_dir_valid(SAVE_BASE_BF16):
            log(f"bf16 base already present and valid at {SAVE_BASE_BF16}; not re-saving")
        else:
            if os.path.isdir(SAVE_BASE_BF16):
                import shutil

                log(
                    f"removing INVALID partial bf16 dir {SAVE_BASE_BF16} (failed gate) before re-saving"
                )
                shutil.rmtree(SAVE_BASE_BF16)
            manifest["base_bf16_gate"] = save_full_bf16(model, SAVE_BASE_BF16, tok)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    if INIT_ADAPTER:
        model = PeftModel.from_pretrained(model, INIT_ADAPTER, is_trainable=True)
        log(f"continuing adapter weights from {INIT_ADAPTER} with a fresh optimizer")
    else:
        model = get_peft_model(model, lora_config())
    model.print_trainable_parameters()
    manifest["adapter_inventory"] = trainable_inventory(model)
    manifest["peft_config"] = json.loads(
        json.dumps(model.peft_config["default"].to_dict(), default=str)
    )
    json.dump(manifest, open(os.path.join(OUT_DIR, "run_manifest.json"), "w"), indent=1)

    if not SKIP_TRAIN:
        if LR is None:
            raise ValueError("LR must be set explicitly (no default learning rate)")
        ds = PoolDataset(TRAIN_JSONL, tok)
        manifest["dataset"] = {
            "rows_used": len(ds),
            "dropped_overlength": ds.dropped_overlength,
            "converter_rejects": ds.converter_rejects,
            "epochs_at_max_steps": round(MAX_STEPS * BATCH * ACC / max(1, len(ds)), 3),
        }
        args = TrainingArguments(
            output_dir=OUT_DIR,
            max_steps=MAX_STEPS,
            num_train_epochs=1.0,
            per_device_train_batch_size=BATCH,
            gradient_accumulation_steps=ACC,
            learning_rate=LR,
            lr_scheduler_type="constant",
            warmup_steps=0,
            weight_decay=0.0,
            adam_beta1=0.9,
            adam_beta2=0.95,
            adam_epsilon=1e-8,
            max_grad_norm=1.0,
            bf16=True,
            logging_steps=1,
            save_strategy="steps",
            save_steps=SAVE_EVERY,
            save_total_limit=None,
            report_to=[],
            remove_unused_columns=False,
            seed=SEED,
            data_seed=SEED,
            gradient_checkpointing=True,
            dataloader_drop_last=False,
        )
        trainer_cls = Trainer
        if os.environ.get("CHUNKED_CE") == "1":
            import torch.nn.functional as F

            class ChunkedCETrainer(Trainer):
                def compute_loss(self, model, inputs, return_outputs=False, **kw):
                    labels = inputs.pop("labels")
                    out = model(**inputs)
                    logits = out.logits[:, :-1, :]
                    labs = labels[:, 1:]
                    C = 2048
                    loss_sum = logits.new_zeros((), dtype=torch.float32)
                    n_valid = (labs != -100).sum()
                    for i in range(0, labs.shape[1], C):
                        sl = logits[:, i : i + C, :].float()
                        ll = labs[:, i : i + C]
                        loss_sum = loss_sum + F.cross_entropy(
                            sl.reshape(-1, sl.shape[-1]),
                            ll.reshape(-1),
                            ignore_index=-100,
                            reduction="sum",
                        )
                    denom = kw.get("num_items_in_batch") or n_valid.clamp(min=1)
                    loss = loss_sum / denom
                    return (loss, out) if return_outputs else loss

            trainer_cls = ChunkedCETrainer
        trainer = trainer_cls(model=model, args=args, train_dataset=ds, data_collator=collate)
        last = sorted(
            glob.glob(os.path.join(OUT_DIR, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1])
        )
        resume = last[-1] if last else None
        if resume:
            log(f"RESUMING from {resume} (optimizer state restored)")
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        trainer.train(resume_from_checkpoint=resume)
        manifest["train"] = {
            "wall_s": round(time.time() - t0),
            "resumed_from": resume,
            "peak_mem_gib_per_gpu": [
                round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(n)
            ],
            "log_history_tail": trainer.state.log_history[-5:],
            "global_step": trainer.state.global_step,
        }
        model.save_pretrained(os.path.join(OUT_DIR, "adapter_final"))
        log("adapter saved")
    json.dump(manifest, open(os.path.join(OUT_DIR, "run_manifest.json"), "w"), indent=1)

    if MERGE_OUT:
        log("merging adapter into the bf16 base for standalone serving")
        merged = model.merge_and_unload()
        manifest["merged_bf16_gate"] = save_full_bf16(merged, MERGE_OUT, tok)
        json.dump(manifest, open(os.path.join(OUT_DIR, "run_manifest.json"), "w"), indent=1)
    log("DONE")


def _has(pkg: str) -> bool:
    try:
        md.version(pkg)
        return True
    except md.PackageNotFoundError:
        return False


if __name__ == "__main__":
    main()
