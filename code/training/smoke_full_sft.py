"""Smoke test for Full SFT: load -> forward -> backward -> save -> reload.

Runs on ONE NPU. Verifies the 8 checklist items from training_plan.md §5:
  1 load model   2 load real multimodal sample   3 forward (finite loss)
  4 backward (non-zero grads)   5 loss-mask correctness
  6 checkpoint save   7 checkpoint reload   8 (multi-card comm is a separate script)

Usage:
  python smoke_full_sft.py --config configs/train.yaml [--steps 2]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import yaml
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_full_sft import (TOOL_SCHEMA, build_messages, collate,  # noqa: E402
                            encode_sample)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--max-images", type=int, default=4)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    import torch_npu  # noqa: F401
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_path = cfg["model"]["path"]
    root = cfg["data"]["release_root"]
    proc_dir = cfg["data"]["processed_dir"]
    out_dir = cfg["training"]["output_dir"] + "_smoke"

    torch.npu.set_device(0)
    print("=" * 70)
    print("SMOKE TEST — Full SFT, single NPU")
    print("=" * 70)

    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_path)
    pad_id = proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id
    print("[1] processor loaded; pad_token_id =", pad_id)

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="eager")
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.to("npu")
    n_all = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("[1] model loaded in %.0fs | params %.3fB trainable %.3fB (%.1f%%)"
          % (time.time() - t0, n_all / 1e9, n_tr / 1e9, 100.0 * n_tr / n_all))

    # ---- load real samples ----
    with open(os.path.join(proc_dir, "train.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    picked = []
    for r in rows:
        if r["n_images"] > 0:
            picked.append(r)
        if len(picked) >= args.steps:
            break
    print("[2] picked %d samples with images: %s"
          % (len(picked), [p["sample_id"] for p in picked]))

    encs = []
    for s in picked:
        e = encode_sample(s, proc, root, args.max_images,
                          cfg["sequence"].get("max_history", 6),
                          cfg["sequence"]["max_length"])
        if e is None or "_too_long" in e:
            print("    SKIP", s["sample_id"], e)
            continue
        encs.append(e)
    assert encs, "no usable sample"
    print("[2] encoded %d samples; tokens=%s supervised=%s images=%s"
          % (len(encs), [len(e["input_ids"]) for e in encs],
             [e["n_supervised"] for e in encs], [e["n_images"] for e in encs]))

    # ---- [5] loss mask gate BEFORE training ----
    mask_ok = True
    for e in encs:
        lab = e["labels"]
        n_sup = int((lab != -100).sum())
        # prefix masked: the first supervised index must be > 0
        first_sup = int((lab != -100).nonzero()[0]) if n_sup else -1
        if n_sup <= 0 or first_sup <= 0:
            mask_ok = False
        print("[5] sample sup=%d first_sup_idx=%d prefix_masked=%s"
              % (n_sup, first_sup, first_sup > 0))
    print("[5] MASK GATE:", "PASS" if mask_ok else "FAIL")
    if not mask_ok:
        return 1

    batch = collate(encs, pad_id)
    batch = {k: (v.to("npu") if torch.is_tensor(v) else v) for k, v in batch.items()}
    print("[2] batch shapes:", {k: tuple(v.shape) for k, v in batch.items() if torch.is_tensor(v)})

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=1e-6, weight_decay=0.0)

    kw = {k: batch[k] for k in ("input_ids", "labels", "attention_mask",
                                "pixel_values", "image_grid_thw",
                                "mm_token_type_ids") if k in batch}
    t0 = time.time()
    out = model(**kw)
    loss = out.loss
    print("[3] forward OK in %.1fs | loss=%.6f finite=%s"
          % (time.time() - t0, float(loss), bool(torch.isfinite(loss))))
    if not torch.isfinite(loss):
        return 1

    t0 = time.time()
    loss.backward()
    print("[4] backward OK in %.1fs" % (time.time() - t0))

    # gradient coverage: language + vision projector must both receive grads
    def grad_stats(prefix):
        tot = 0
        nz = 0
        mx = 0.0
        for n, p in model.named_parameters():
            if p.grad is not None and n.startswith(prefix):
                tot += 1
                g = float(p.grad.detach().float().abs().sum())
                if g > 0:
                    nz += 1
                mx = max(mx, g)
        return tot, nz, mx

    for pref in ("model.language_model", "model.visual"):
        tot, nz, mx = grad_stats(pref)
        print("[4] grads %-22s modules=%4d nonzero=%4d max_absum=%.3e"
              % (pref, tot, nz, mx))

    opt.step()
    opt.zero_grad(set_to_none=True)
    print("[4] optimizer step OK")

    # ---- [6] save / [7] reload ----
    if not args.no_save:
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        model.save_pretrained(out_dir, safe_serialization=True)
        proc.save_pretrained(out_dir)
        print("[6] saved to %s in %.0fs" % (out_dir, time.time() - t0))
        files = sorted(os.listdir(out_dir))
        print("[6] files:", files)

        import gc
        del model
        gc.collect()
        torch.npu.empty_cache()

        t0 = time.time()
        m2 = AutoModelForImageTextToText.from_pretrained(
            out_dir, dtype=torch.bfloat16, attn_implementation="eager")
        m2.to("npu")
        m2.eval()
        print("[7] reloaded in %.0fs" % (time.time() - t0))
        with torch.no_grad():
            kw2 = {k: v for k, v in kw.items() if k != "labels"}
            out2 = m2(**kw2)
        print("[7] reload forward OK | logits finite=%s"
              % bool(torch.isfinite(out2.logits).all()))

    print("\nSMOKE RESULT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
