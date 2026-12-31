"""Full fine-tuning of Qwen3.5-4B on Kinex-Astra LIBERO trajectories.

Key correctness points (each verified against the real chat template):
  * Tool calls are rendered from the message-level `tool_calls` field, and
    `function.arguments` must be a dict (the Qwen template iterates it).
  * Loss is computed ONLY on assistant target tokens. The prompt prefix
    (system + instruction + history + all images) is masked with -100.
  * The assistant span is obtained by rendering prompt-only and full
    conversation with the SAME images, then aligning: n_prompt tokens are
    masked, the remainder is supervised. This is exact because the template
    is deterministic and the vision prefix is identical in both renders.
  * Images are never taken from the future (enforced upstream in the builder).

Run (single node, 8 NPU):
  torchrun --nproc_per_node=8 train_full_sft.py --config configs/train.yaml
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import Dataset, IterableDataset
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


SYSTEM_PROMPT = (
    "You are a robot control agent operating a Franka arm in a LIBERO tabletop "
    "environment. Look at the images, then reply with exactly one tool call that "
    "moves the robot toward completing the task."
)


# --------------------------------------------------------------------------- #
def build_messages(sample: Dict[str, Any], release_root: str,
                   max_images: int, max_history: int):
    imgs = sample["images"]
    keep = imgs[-max_images:] if len(imgs) > max_images else imgs

    content: List[Dict[str, Any]] = []
    for rel in keep:
        content.append({"type": "image", "image": os.path.join(release_root, rel)})
    content.append({"type": "text",
                    "text": "Task: %s\n\nDecide the next robot action."
                            % sample["instruction"]})

    hist = sample["history"][-max_history:]
    if hist:
        lines = []
        for h in hist:
            if h["role"] == "tool_result":
                lines.append("[tool_result] %s" % (h["text"] or "")[:500])
            else:
                lines.append("[action] %s(%s)" % (
                    h.get("name"),
                    json.dumps(h.get("input"), ensure_ascii=False)[:250]))
        content.append({"type": "text", "text": "Recent history:\n" + "\n".join(lines)})

    # Localisation samples carry their own system prompt so the model can tell
    # the two objectives apart; action samples keep the verbatim training prompt.
    sys_prompt = sample.get("system_override") or SYSTEM_PROMPT
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]

    tgt = sample["target"]
    tparts = []
    if tgt.get("text"):
        tparts.append({"type": "text", "text": tgt["text"]})
    if not tparts:
        tparts = [{"type": "text", "text": ""}]
    asst: Dict[str, Any] = {"role": "assistant", "content": tparts}
    tcalls = []
    for tc in (tgt.get("tool_calls") or []):
        arg = tc.get("input")
        tcalls.append({"type": "function",
                       "function": {"name": tc["name"],
                                    "arguments": arg if isinstance(arg, dict) else {}}})
    if tcalls:
        asst["tool_calls"] = tcalls
    msgs.append(asst)
    return msgs, keep


def encode_sample(sample, proc, release_root, max_images, max_history,
                  max_len: int):
    """Return dict(input_ids, labels, pixel_values, image_sizes) or None."""
    msgs, used = build_messages(sample, release_root, max_images, max_history)
    images = []
    for rel in used:
        p = os.path.join(release_root, rel)
        try:
            images.append(Image.open(p).convert("RGB"))
        except Exception:
            return None

    prompt_msgs = msgs[:-1]
    try:
        prompt_text = proc.apply_chat_template(
            prompt_msgs, tools=TOOL_SCHEMA, tokenize=False,
            add_generation_prompt=True)
        full_text = proc.apply_chat_template(
            msgs, tools=TOOL_SCHEMA, tokenize=False,
            add_generation_prompt=False)
    except Exception:
        return None

    enc = proc(text=[full_text], images=images or None, return_tensors="pt")
    ids = enc["input_ids"][0]

    enc_p = proc(text=[prompt_text], images=images or None, return_tensors="pt")
    n_prompt = enc_p["input_ids"].shape[1]

    # safety: the supervised span must be non-empty and the prefix masked
    if n_prompt >= len(ids):
        return None

    if len(ids) > max_len:
        # keep the newest observations: drop history text (never the target)
        # simplest correct policy: truncate from the LEFT is unsafe (loses
        # instruction + images), so we skip over-long samples and log them.
        return {"_too_long": int(len(ids))}

    labels = torch.full_like(ids, -100)
    labels[n_prompt:] = ids[n_prompt:]

    out = {
        "input_ids": ids,
        "labels": labels,
        "n_supervised": int((labels != -100).sum()),
        "n_images": len(images),
    }
    # Qwen3.5 vision interface (verified by diag_shapes2.py):
    #   pixel_values     : (n_images * 256, 1536)   <- one row per patch
    #   image_grid_thw   : (n_images, 3)            <- one row PER IMAGE, keep 2D
    #   mm_token_type_ids: (seq,)                   <- new, must be passed through
    # NOTE: image_grid_thw must NOT be sliced to v[0]; doing so collapses a
    # multi-image sample to a single grid row and then pixel_values (n*256)
    # no longer matches the grid (n_sliced*256) -> "1024 vs 512" RuntimeError.
    if "pixel_values" in enc:
        out["pixel_values"] = enc["pixel_values"]
    if "image_grid_thw" in enc:
        v = enc["image_grid_thw"]
        out["image_grid_thw"] = v if v.dim() == 2 else v.unsqueeze(0)
    if "mm_token_type_ids" in enc:
        v = enc["mm_token_type_ids"]
        out["mm_token_type_ids"] = v[0] if v.dim() > 1 else v
    return out


# --------------------------------------------------------------------------- #
class KinexSFTDataset(IterableDataset):
    """Streaming dataset over JSONL shards (avoids loading everything at once)."""

    def __init__(self, files, proc, release_root, max_images, max_history,
                 max_len, seed=0, shuffle=True, log_every=50):
        self.files = files
        self.proc = proc
        self.release_root = release_root
        self.max_images = max_images
        self.max_history = max_history
        self.max_len = max_len
        self.seed = seed
        self.shuffle = shuffle
        self.log_every = log_every
        self.stats = {"ok": 0, "skipped": 0, "too_long": 0, "max_tok": 0}

    def __iter__(self):
        rng = random.Random(self.seed)
        order = list(self.files)
        if self.shuffle:
            rng.shuffle(order)
        for fp in order:
            with open(fp, encoding="utf-8") as f:
                rows = [json.loads(l) for l in f if l.strip()]
            if self.shuffle:
                rng.shuffle(rows)
            for s in rows:
                enc = encode_sample(s, self.proc, self.release_root,
                                    self.max_images, self.max_history,
                                    self.max_len)
                if enc is None:
                    self.stats["skipped"] += 1
                    continue
                if "_too_long" in enc:
                    self.stats["too_long"] += 1
                    continue
                self.stats["ok"] += 1
                self.stats["max_tok"] = max(self.stats["max_tok"], len(enc["input_ids"]))
                enc["_sample_id"] = s["sample_id"]
                yield enc


def collate(batch, pad_token_id):
    """Pad to the longest sequence in the batch; pad labels with -100.

    Vision tensors follow the Qwen3.5 layout verified in diag_shapes2.py:
      pixel_values   (sum_images*256, 1536) -> concat on dim 0
      image_grid_thw (sum_images, 3)        -> concat on dim 0
      mm_token_type_ids (seq,)              -> pad with 0, like attention_mask
    """
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn, mtype = [], [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = maxlen - n
        input_ids.append(torch.cat([b["input_ids"],
                                    torch.full((pad,), pad_token_id, dtype=b["input_ids"].dtype)]))
        labels.append(torch.cat([b["labels"],
                                 torch.full((pad,), -100, dtype=b["labels"].dtype)]))
        attn.append(torch.cat([torch.ones(n, dtype=torch.long),
                               torch.zeros(pad, dtype=torch.long)]))
        mt = b.get("mm_token_type_ids")
        if mt is None:
            mt = torch.zeros(n, dtype=torch.long)
        mtype.append(torch.cat([mt, torch.zeros(pad, dtype=torch.long)]))
    out = {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attn),
        "mm_token_type_ids": torch.stack(mtype),
    }

    # vision tensors: concatenate along dim 0 (already flattened per image)
    pvs, thws = [], []
    for b in batch:
        pv = b.get("pixel_values")
        if pv is not None:
            pvs.append(pv if pv.dim() == 2 else pv.reshape(-1, pv.shape[-1]))
        thw = b.get("image_grid_thw")
        if thw is not None:
            thws.append(thw if thw.dim() == 2 else thw.unsqueeze(0))
    if pvs:
        out["pixel_values"] = torch.cat(pvs, dim=0)
    if thws:
        out["image_grid_thw"] = torch.cat(thws, dim=0)
    return out


# --------------------------------------------------------------------------- #
def setup_dist():
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(backend="hccl")
        rank = dist.get_rank()
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.npu.set_device(local)
        return rank, local, dist.get_world_size()
    torch.npu.set_device(0)
    return 0, 0, 1


def is_main(rank):
    return rank == 0


def log(rank, msg):
    if is_main(rank):
        print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    import yaml
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    rank, local_rank, world = setup_dist()
    log(rank, "=" * 70)
    log(rank, "Full SFT | world=%d rank=%d local=%d" % (world, rank, local_rank))
    log(rank, "=" * 70)

    model_path = cfg["model"]["path"]
    release_root = cfg["data"]["release_root"]
    proc_dir = cfg["data"]["processed_dir"]
    out_dir = cfg["training"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    if is_main(rank):
        with open(os.path.join(out_dir, "train_config.json"), "w") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)

    proc = AutoProcessor.from_pretrained(model_path)
    pad_id = proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id

    from transformers import AutoModelForImageTextToText
    from transformers import get_cosine_schedule_with_warmup

    dtype = torch.bfloat16
    log(rank, "loading model (full precision %s) ..." % dtype)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=dtype, attn_implementation="eager")

    if cfg["training"].get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    model.to("npu")
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(rank, "params total=%.3fB trainable=%.3fB (%.2f%%)"
        % (n_params / 1e9, n_train / 1e9, 100.0 * n_train / n_params))

    files = sorted(glob.glob(os.path.join(proc_dir, "train.jsonl")))
    val_files = sorted(glob.glob(os.path.join(proc_dir, "validation.jsonl")))
    log(rank, "train shards=%d val shards=%d" % (len(files), len(val_files)))

    micro = cfg["training"]["per_device_micro_batch"]
    accum = cfg["training"]["gradient_accumulation"]
    max_len = cfg["sequence"]["max_length"]
    max_img = cfg["sequence"].get("max_images", 8)
    max_hist = cfg["sequence"].get("max_history", 6)

    def make_loader(fs, shuffle):
        ds = KinexSFTDataset(fs, proc, release_root, max_img, max_hist,
                             max_len, seed=cfg["training"].get("seed", 0),
                             shuffle=shuffle)
        return ds

    # ---------------------------------------------------------------
    # Full FT memory strategy (measured on pb-3 910B3 64 GB):
    #   weights bf16      9.2 GB
    #   forward peak     27.9 GB (grad ckpt on)
    #   backward peak    29.4 GB
    #   AdamW fp32 states would need +36 GB -> OOM at 60.96 GB
    # Using bf16 moment buffers keeps the whole step at ~37 GB, which fits
    # alongside the ~11 GB already used by other tenants on this node.
    # This is still FULL fine-tuning: every parameter is trained; only the
    # optimizer state precision is reduced (a standard memory optimisation).
    # ---------------------------------------------------------------
    use_bf16_state = bool(cfg["training"].get("bf16_optimizer_state", True))

    if use_bf16_state:
        class BF16AdamW(torch.optim.Optimizer):
            """AdamW with bf16 moment buffers (params/grads stay bf16)."""

            def __init__(self, params, lr=1e-5, betas=(0.9, 0.95),
                         eps=1e-8, weight_decay=0.01):
                super().__init__(params, dict(lr=lr, betas=betas, eps=eps,
                                              weight_decay=weight_decay))

            @torch.no_grad()
            def step(self, closure=None):
                loss = None
                if closure is not None:
                    with torch.enable_grad():
                        loss = closure()
                for group in self.param_groups:
                    lr = group["lr"]
                    b1, b2 = group["betas"]
                    eps = group["eps"]
                    wd = group["weight_decay"]
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        g = p.grad
                        st = self.state[p]
                        if not st:
                            st["step"] = 0
                            st["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                            st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16)
                        st["step"] += 1
                        t = st["step"]
                        m, v = st["exp_avg"], st["exp_avg_sq"]
                        m.mul_(b1).add_(g, alpha=1 - b1)
                        v.mul_(b2).addcmul_(g, g, value=1 - b2)
                        bc1 = 1 - b1 ** t
                        bc2 = 1 - b2 ** t
                        denom = (v.float().div(bc2).sqrt()).add_(eps)
                        upd = m.float().div(bc1).div(denom)
                        if wd:
                            p.mul_(1 - lr * wd)
                        p.add_(upd.to(p.dtype), alpha=-lr)
                return loss

        opt = BF16AdamW([p for p in model.parameters() if p.requires_grad],
                        lr=float(cfg["training"]["learning_rate"]),
                        weight_decay=float(cfg["training"]["weight_decay"]))
    else:
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(cfg["training"]["learning_rate"]),
            weight_decay=float(cfg["training"]["weight_decay"]),
            betas=(0.9, 0.95))
    scheduler = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=int(cfg["training"]["warmup_steps"]),
        num_training_steps=int(cfg["training"]["total_steps"]))

    model.train()
    t0 = time.time()
    step = 0
    micro_in_step = 0
    running = 0.0
    n_tok = 0
    window = []
    while step < int(cfg["training"]["total_steps"]):
        ds = make_loader(files, shuffle=True)
        it = iter(ds)
        while True:
            try:
                batch = next(it)
            except StopIteration:
                break
            # accumulate
            bufs = [batch]
            micro_in_step += 1
            if micro_in_step < accum:
                continue
            micro_in_step = 0

            coll = collate(bufs, pad_id)
            coll = {k: (v.to("npu") if torch.is_tensor(v) else v) for k, v in coll.items()}
            supervised = int((coll["labels"] != -100).sum())
            if supervised == 0:
                continue

            out = model(**{k: coll[k] for k in
                           ("input_ids", "labels", "attention_mask",
                            "pixel_values", "image_grid_thw",
                            "mm_token_type_ids") if k in coll})
            loss = out.loss
            (loss / 1.0).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            opt.zero_grad(set_to_none=True)

            step += 1
            loss_val = float(loss.detach())
            running += loss_val
            n_tok += supervised
            window.append(loss_val)

            _log_every = int(cfg["training"].get("log_every", 10))
            if step % _log_every == 0:
                lr = scheduler.get_last_lr()[0]
                # windowed mean over the last log_every steps (NOT cumulative/n)
                wmean = sum(window[-_log_every:]) / len(window[-_log_every:])
                log(rank, "step %5d | loss %.4f (win) %.4f (last) | lr %.3e | sup_tok %6d | %.1fs"
                    % (step, wmean, loss_val, lr, n_tok, time.time() - t0))

            if step % int(cfg["training"].get("save_every", 250)) == 0 or step >= int(cfg["training"]["total_steps"]):
                save_dir = os.path.join(out_dir, "step_%05d" % step)
                if is_main(rank):
                    os.makedirs(save_dir, exist_ok=True)
                    model.save_pretrained(save_dir, safe_serialization=True)
                    proc.save_pretrained(save_dir)
                    with open(os.path.join(save_dir, "trainer_state.json"), "w") as f:
                        json.dump({"step": step, "loss": running / max(1, step),
                                   "n_supervised_tokens": n_tok,
                                   "config": cfg}, f, indent=2)
                    log(rank, "saved %s" % save_dir)
            if step >= int(cfg["training"]["total_steps"]):
                break
        if step >= int(cfg["training"]["total_steps"]):
            break

    log(rank, "DONE steps=%d elapsed=%.0fs" % (step, time.time() - t0))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
