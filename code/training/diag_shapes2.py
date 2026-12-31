"""Diagnostic v2: use REAL chat-template text (which contains image_pad tokens)."""
import json
import os
import sys

import torch
from PIL import Image
from transformers import AutoProcessor

MODEL, PROC_DIR, ROOT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_full_sft import TOOL_SCHEMA, build_messages

proc = AutoProcessor.from_pretrained(MODEL)
rows = [json.loads(l) for l in open(os.path.join(PROC_DIR, "train.jsonl"),
                                    encoding="utf-8")]
s = next(r for r in rows if r["n_images"] >= 3)
print("sample", s["sample_id"], "| available images", s["n_images"])


def enc(n_img):
    msgs, used = build_messages(s, ROOT, max_images=n_img, max_history=2)
    full = proc.apply_chat_template(msgs, tools=TOOL_SCHEMA, tokenize=False,
                                    add_generation_prompt=False)
    prompt = proc.apply_chat_template(msgs[:-1], tools=TOOL_SCHEMA,
                                      tokenize=False, add_generation_prompt=True)
    imgs = [Image.open(os.path.join(ROOT, r)).convert("RGB") for r in used]
    n_pad_full = full.count("<|image_pad|>")
    n_pad_prompt = prompt.count("<|image_pad|>")
    e_full = proc(text=[full], images=imgs, return_tensors="pt")
    e_prompt = proc(text=[prompt], images=imgs, return_tensors="pt")
    print("\n=== n_img=%d ===" % n_img)
    print(" images passed      :", len(imgs))
    print(" image_pad in full  :", n_pad_full)
    print(" image_pad in prompt:", n_pad_prompt)
    for name, e in (("full", e_full), ("prompt", e_prompt)):
        print(" [%s] keys:" % name)
        for k, v in e.items():
            print("    %-16s %s" % (k, tuple(v.shape) if hasattr(v, "shape") else v))
        if "image_grid_thw" in e:
            print("    grid_thw rows:", e["image_grid_thw"].shape[0],
                  "| values:", e["image_grid_thw"].tolist())
    print(" full tokens  :", e_full["input_ids"].shape[1])
    print(" prompt tokens:", e_prompt["input_ids"].shape[1])


for n in (1, 2, 3):
    enc(n)
