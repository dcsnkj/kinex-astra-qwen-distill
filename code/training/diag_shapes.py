"""Diagnostic: print exactly what the processor returns for N images."""
import json
import os
import sys

import torch
from PIL import Image
from transformers import AutoProcessor

MODEL = sys.argv[1]
PROC_DIR = sys.argv[2]
ROOT = sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 2

proc = AutoProcessor.from_pretrained(MODEL)
rows = [json.loads(l) for l in open(os.path.join(PROC_DIR, "train.jsonl"),
                                    encoding="utf-8")]
s = next(r for r in rows if r["n_images"] >= N)
rels = s["images"][-N:]
imgs = [Image.open(os.path.join(ROOT, r)).convert("RGB") for r in rels]
print("sample", s["sample_id"], "| images", len(imgs))

# single
e1 = proc(text=["hello"], images=imgs[:1], return_tensors="pt")
print("\n-- 1 image --")
for k, v in e1.items():
    print(" ", k, tuple(v.shape) if hasattr(v, "shape") else v)

# batched list form
e2 = proc(text=["hello", "hi"], images=[imgs[0], imgs[1]], return_tensors="pt",
          padding=True)
print("\n-- 2 texts x 2 images (batched list) --")
for k, v in e2.items():
    print(" ", k, tuple(v.shape) if hasattr(v, "shape") else v)

# nested batch form: text=[text_with_2_imgs], images=[ [img,img] ]
e3 = proc(text=["hello"], images=[imgs], return_tensors="pt")
print("\n-- text=[t], images=[[i,i]] (nested) --")
for k, v in e3.items():
    print(" ", k, tuple(v.shape) if hasattr(v, "shape") else v)
if "image_grid_thw" in e3:
    print(" grid_thw content:\n", e3["image_grid_thw"])
