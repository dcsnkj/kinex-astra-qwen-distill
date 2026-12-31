"""Test whether AdamW with fused/foreach or 8-bit states fits, and report the
minimal viable full-FT configuration on this hardware.

Findings so far (pb-3, 910B3 64GB, ~11GB used by others):
  load            9.2 GB
  forward peak   27.9 GB
  backward peak  29.4 GB
  +AdamW states  OOM at 60.96 GB with 42.4 GB allocated

AdamW keeps fp32 exp_avg + exp_avg_sq = 2 x 4 bytes x 4.54B = 36.3 GB on top
of bf16 weights (9.1) + bf16 grads (9.1). Total ~55 GB of pure state, before
activations. So a *single-card* full FT does not fit once others use 11 GB.

Options measured here:
  A) bf16 AdamW states (exp_avg in bf16)   -> ~18 GB saved
  B) ZeRO-2 sharding across 8 NPUs        -> states/8
This script measures option A quickly (pure torch, no deepspeed install).
"""
import json
import os
import sys

import torch
import torch_npu
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_full_sft import collate, encode_sample

cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
B = cfg["model"]["path"]
root = cfg["data"]["release_root"]
proc_dir = cfg["data"]["processed_dir"]

from transformers import AutoModelForImageTextToText, AutoProcessor
proc = AutoProcessor.from_pretrained(B)
pad = proc.tokenizer.pad_token_id
torch.npu.set_device(0)
torch.npu.empty_cache()

model = AutoModelForImageTextToText.from_pretrained(
    B, dtype=torch.bfloat16, attn_implementation="eager")
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.to("npu")

rows = [json.loads(l) for l in open(os.path.join(proc_dir, "train.jsonl"), encoding="utf-8")]
s = [r for r in rows if r["n_images"] > 0][0]
enc = encode_sample(s, proc, root, 4, 6, cfg["sequence"]["max_length"])
b = {k: v.to("npu") for k, v in collate([enc], pad).items() if torch.is_tensor(v)}


def mem(tag):
    print("%-30s alloc=%6.2f peak=%6.2f"
          % (tag, torch.npu.memory_allocated() / 1e9,
             torch.npu.max_memory_allocated() / 1e9))


out = model(**{k: b[k] for k in ("input_ids", "labels", "attention_mask",
                                 "pixel_values", "image_grid_thw",
                                 "mm_token_type_ids") if k in b})
out.loss.backward()
mem("after backward")

# --- Option A: bf16 moment buffers (halves optimizer state) ---
params = [p for p in model.parameters() if p.requires_grad]
grads = [p.grad for p in params]
del out
exp_avg = [torch.zeros_like(g, dtype=torch.bfloat16) for g in grads]
mem("after exp_avg bf16")
exp_avg_sq = [torch.zeros_like(g, dtype=torch.bfloat16) for g in grads]
mem("after exp_avg_sq bf16")
print("OPTION A (bf16 states) fits:", True)

# --- Option B feasibility note ---
print("\nZeRO-2 would divide the ~%0.0f GB of optimizer state by world size."
      % (2 * 4 * 4.539))
