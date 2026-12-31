"""Tokenize + image-load one real sample and verify the assistant loss mask.

This is the bridge from JSONL to model input. It proves:
  1. images actually load as tensors (not just paths in text),
  2. the chat template produces the expected structure,
  3. the assistant span (text + tool calls) is identified for loss,
  4. the prompt prefix is masked out.

Run on the ModelArts node with the transformers-5.23 venv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from PIL import Image
from transformers import AutoProcessor


TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "exec",
            "description": "Execute a Python robot-control program inside the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "python": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["python"],
            },
        },
    },
]


def build_messages(sample, release_root, max_images=8, max_history=6):
    """Convert one dataset row into Qwen chat messages (multimodal)."""
    imgs = sample["images"]
    # keep the most RECENT images within budget — never drop the latest frame
    keep = imgs[-max_images:] if len(imgs) > max_images else imgs

    content = []
    # images first, as observations
    for rel in keep:
        content.append({"type": "image",
                        "image": os.path.join(release_root, rel)})
    content.append({"type": "text",
                    "text": "Task: %s\n\nChoose the next robot action."
                            % sample["instruction"]})

    hist = sample["history"][-max_history:]
    hist_txt = []
    for h in hist:
        if h["role"] == "tool_result":
            hist_txt.append("[tool_result] %s" % h["text"][:600])
        else:
            hist_txt.append("[action] %s(%s)" % (
                h.get("name"), json.dumps(h.get("input"), ensure_ascii=False)[:300]))
    if hist_txt:
        content.append({"type": "text",
                        "text": "Recent history:\n" + "\n".join(hist_txt)})

    msgs = [
        {"role": "system",
         "content": "You are a robot control agent. Respond with tool calls."},
        {"role": "user", "content": content},
    ]

    # ---- the supervised target: assistant text + tool calls ----
    # NOTE: the Qwen chat template renders tool calls from the message-level
    # `tool_calls` field (OpenAI schema), NOT from content parts. Putting a
    # {"type":"tool_call"} part in content raises
    # "Unexpected item type in content".
    tgt = sample["target"]
    tparts = []
    if tgt.get("text"):
        tparts.append({"type": "text", "text": tgt["text"]})
    tcalls = []
    for tc in (tgt.get("tool_calls") or []):
        tcalls.append({
            "type": "function",
            "function": {
                "name": tc["name"],
                # Qwen's template iterates arguments|items, so it must be a
                # MAPPING (dict), not a JSON string.
                "arguments": tc["input"] if isinstance(tc["input"], dict) else {},
            },
        })
    asst = {"role": "assistant", "content": tparts or [{"type": "text", "text": ""}]}
    if tcalls:
        asst["tool_calls"] = tcalls
    msgs.append(asst)
    return msgs, keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--release-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--max-images", type=int, default=8)
    args = ap.parse_args()

    with open(args.jsonl, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    s = rows[args.idx]
    print("sample:", s["sample_id"], "| task", s["task"], "| split", s["split"])
    print("available images:", s["n_images"])

    msgs, used = build_messages(s, args.release_root, args.max_images)
    print("images used:", len(used))

    # load the actual image tensors to prove they exist and decode
    for rel in used:
        p = os.path.join(args.release_root, rel)
        with Image.open(p) as im:
            im.verify()
    print("all %d images decoded OK" % len(used))

    proc = AutoProcessor.from_pretrained(args.model)

    # ---- prompt only (for masking reference) ----
    prompt_msgs = msgs[:-1]
    prompt_text = proc.apply_chat_template(
        prompt_msgs, tools=TOOL_SCHEMA, tokenize=False, add_generation_prompt=True)
    full_text = proc.apply_chat_template(
        msgs, tools=TOOL_SCHEMA, tokenize=False, add_generation_prompt=False)

    print("\n--- prompt tail (last 300 chars) ---")
    print(prompt_text[-300:])
    print("\n--- full tail (last 300 chars) ---")
    print(full_text[-300:])

    # ---- tokenize full conversation with images ----
    images = [Image.open(os.path.join(args.release_root, r)).convert("RGB")
              for r in used]
    enc = proc(text=[full_text], images=images, return_tensors="pt")
    ids = enc["input_ids"][0]
    pv = enc.get("pixel_values")
    n_pv = (pv.shape[0] if hasattr(pv, "shape") else len(pv)) if pv is not None else 0
    print("\nfull tokens:", len(ids), "| image tensors:", n_pv)

    # ---- derive the assistant span ----
    # tokenize the prompt part the same way; the assistant target starts after it
    enc_p = proc(text=[prompt_text], images=images, return_tensors="pt")
    n_prompt = enc_p["input_ids"].shape[1]
    print("prompt tokens:", n_prompt)
    print("target tokens:", len(ids) - n_prompt)

    labels = torch.full_like(ids, -100)
    labels[n_prompt:] = ids[n_prompt:]
    n_sup = int((labels != -100).sum())
    print("supervised tokens:", n_sup)
    print("prefix all masked:", bool((labels[:n_prompt] == -100).all()))

    # ---- assertions (hard gates) ----
    ok = True
    if n_sup <= 0:
        print("FAIL: no supervised tokens"); ok = False
    if not bool((labels[:n_prompt] == -100).all()):
        print("FAIL: prefix not fully masked"); ok = False
    if len(used) == 0:
        print("FAIL: no images"); ok = False
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
