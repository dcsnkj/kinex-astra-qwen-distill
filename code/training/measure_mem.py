"""Measure real peak HBM for Full FT on one sample (informs 8-card feasibility)."""
import json
import os
import sys

import torch
import torch_npu
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_full_sft import collate, encode_sample

cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
model_path = cfg["model"]["path"]
root = cfg["data"]["release_root"]
proc_dir = cfg["data"]["processed_dir"]


def mem(tag):
    alloc = torch.npu.memory_allocated() / 1e9
    res = torch.npu.memory_reserved() / 1e9
    peak = torch.npu.max_memory_allocated() / 1e9
    print("%-28s alloc=%6.2f GB reserved=%6.2f GB peak=%6.2f GB" % (tag, alloc, res, peak))


from transformers import AutoModelForImageTextToText, AutoProcessor
proc = AutoProcessor.from_pretrained(model_path)
pad = proc.tokenizer.pad_token_id
torch.npu.set_device(0)
torch.npu.empty_cache()

model = AutoModelForImageTextToText.from_pretrained(
    model_path, dtype=torch.bfloat16, attn_implementation="eager")
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.to("npu")
mem("after model load")

rows = [json.loads(l) for l in open(os.path.join(proc_dir, "train.jsonl"), encoding="utf-8")]
picked = [r for r in rows if r["n_images"] > 0][:1]
enc = encode_sample(picked[0], proc, root, 4, 6, cfg["sequence"]["max_length"])
b = collate([enc], pad)
b = {k: v.to("npu") for k, v in b.items() if torch.is_tensor(v)}
mem("after batch to npu")

out = model(**{k: b[k] for k in ("input_ids", "labels", "attention_mask",
                                 "pixel_values", "image_grid_thw",
                                 "mm_token_type_ids") if k in b})
loss = out.loss
mem("after forward")
loss.backward()
mem("after backward (has grads)")

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-6)
opt.step()
mem("after optimizer step (AdamW states)")
print("\nPEAK %.2f GB total" % (torch.npu.max_memory_allocated() / 1e9))
