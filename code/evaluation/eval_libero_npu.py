"""Closed-loop LIBERO evaluation driver for the Qwen3.5 Astra SFT student.

The prompt is built EXACTLY like the training code
(code/training/train_full_sft.py::build_messages) so that inference is in
distribution:

    system : the training SYSTEM_PROMPT verbatim
    user   : [image]*n  +  "Task: {instruction}\\n\\nDecide the next robot action."
             + optional "Recent history:\\n..." block
    assistant target: message-level tool_calls with `arguments` as a dict

The model's own tool call is parsed and executed through the restricted
interpreter; the environment's OWN success signal decides the outcome. No
scripted action ever stands in for the model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("KINEX_ENV_DIR", "/home/ma-user/eval_code"))

from qwen_libero_adapter import SafeProgram, extract_program, parse_tool_call  # noqa: E402

# ---- verbatim from train_full_sft.py ----
SYSTEM_PROMPT = (
    "You are a robot control agent operating a Franka arm in a LIBERO tabletop "
    "environment. Look at the images, then reply with exactly one tool call that "
    "moves the robot toward completing the task."
)
TOOL_SCHEMA = [
    {"type": "function",
     "function": {"name": "exec",
                  "description": "Execute a Python robot-control program inside the sandbox.",
                  "parameters": {"type": "object",
                                 "properties": {"python": {"type": "string"},
                                                "description": {"type": "string"}},
                                 "required": ["python"]}}},
]

MAX_IMAGES = 8
MAX_HISTORY = 6

SUITE_OF = {}
for _i in range(1, 41):
    if _i <= 10:
        SUITE_OF[_i] = ("libero_10", _i - 1)
    elif _i <= 20:
        SUITE_OF[_i] = ("libero_spatial", _i - 11)
    elif _i <= 30:
        SUITE_OF[_i] = ("libero_object", _i - 21)
    else:
        SUITE_OF[_i] = ("libero_goal", _i - 31)


class ModelPolicy:
    def __init__(self, model_path, device="npu:0"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map={"": device}).eval()
        self.device = device
        self.model_path = model_path

    def build_msgs(self, images, instruction, history):
        """Mirror train_full_sft.py::build_messages (prompt part only)."""
        content = []
        for img in images:
            content.append({"type": "image", "image": img})
        content.append({"type": "text",
                        "text": "Task: %s\n\nDecide the next robot action."
                                % instruction})
        hist = history[-MAX_HISTORY:] if history else []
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
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content}]

    @torch.inference_mode()
    def act(self, images, instruction, history):
        msgs = self.build_msgs(images, instruction, history)
        # CRITICAL: the SFT targets were produced with the thinking block
        # ALREADY CLOSED ("<|im_start|>assistant\n<think>\n\n</think>\n\n
        # <tool_call>..."), because the teacher's reasoning was not supervised.
        # With the default (thinking enabled) the prompt instead ends at
        # "<|im_start|>assistant\n<think>\n", so the model must first generate a
        # whole chain of thought and close the block itself; with only 512 new
        # tokens it never reaches the tool call and every decision is a parse
        # failure. enable_thinking=False reproduces the trained prefix exactly.
        prompt = self.proc.apply_chat_template(
            msgs, tools=TOOL_SCHEMA, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        inputs = self.proc(text=[prompt], images=images,
                           return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=768, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        return self.proc.batch_decode(gen, skip_special_tokens=True)[0]


def make_env(task_num, init_idx):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    suite, idx = SUITE_OF[task_num]
    bm = benchmark.get_benchmark_dict()[suite]()
    task = bm.get_task(idx)
    bddl = os.path.join(get_libero_path("bddl_files"),
                        task.problem_folder, task.bddl_file)
    inits = bm.get_task_init_states(idx)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    return env, task, inits, task.language, suite


def run_episode(policy, task_num, init_idx, max_decisions, verbose=False,
                instruction_override=None):
    from kinex_libero_env import KinexLibero

    env, task, inits, native_instr, suite = make_env(task_num, init_idx)
    # The model was trained on the MEASURED instruction (Kinex rewrote 25/40
    # LIBERO instructions); evaluation must use the same wording.
    instruction = instruction_override or native_instr
    rec = {"task": task_num, "suite": suite, "init_idx": init_idx,
           "native_instruction": native_instr,
           "instruction_used": instruction,
           "decisions": 0, "invalid_tool": 0, "parse_fail": 0,
           "exec_failed": 0, "success": False, "actions": [],
           "model": getattr(policy, "model_path", "?")}
    t0 = time.time()
    try:
        kx = KinexLibero(env, task_instruction=instruction,
                         init_state=inits[init_idx % len(inits)])
        kx.settle()
        history = []
        for step in range(max_decisions):
            pair = kx.render_pair()
            main_img = Image.fromarray(pair["camera"][::-1])
            wrist_img = Image.fromarray(pair["camera_wrist"][::-1])
            txt = policy.act([main_img, wrist_img], instruction, history)
            rec["decisions"] += 1
            if verbose:
                print("  [%d] RAW: %s" % (step, txt[:500].replace("\n", " ")), flush=True)
            pr = parse_tool_call(txt)
            if not pr.ok:
                rec["parse_fail"] += 1
                history.append({"role": "tool_result",
                                "text": "no tool call produced"})
                if verbose:
                    print("  [%d] parse fail: %s" % (step, (pr.error or "")[:120]), flush=True)
                # A model that cannot produce a valid call wastes the step; it is
                # NOT substituted with a scripted action.
                if rec["parse_fail"] >= 3:
                    rec["terminated_reason"] = "repeated_parse_failure"
                    break
                continue
            call = pr.calls[0]
            prog = extract_program(call)
            if prog is None:
                rec["invalid_tool"] += 1
                history.append({"role": "tool_result", "text": "invalid tool arguments"})
                continue
            sp = SafeProgram(prog)
            if sp.error and not sp.ops:
                rec["invalid_tool"] += 1
                history.append({"role": "tool_result", "text": "blocked: %s" % sp.error})
                if verbose:
                    print("  [%d] blocked: %s" % (step, sp.error), flush=True)
                continue
            summ = sp.run(kx)
            rec["actions"].append({"step": step, "ops": len(sp.ops),
                                   "executed": summ["executed"],
                                   "failed": summ["failed"]})
            if summ["failed"]:
                rec["exec_failed"] += len(summ["failed"])
            history.append({"role": "assistant_tool_call", "name": call.name,
                            "input": {"python": prog}})
            if verbose:
                print("  [%d] prog=%s" % (step, (prog or "")[:400].replace("\n", " ")), flush=True)
                print("  [%d] executed=%d failed=%s" % (step, summ["executed"], summ["failed"]), flush=True)
            if summ["success"] or kx.check_success():
                rec["success"] = True
                rec["terminated_reason"] = "success"
                break
            if kx.used >= kx.budget:
                rec["terminated_reason"] = "budget"
                break
        else:
            rec["terminated_reason"] = "max_decisions"
    except Exception as e:
        import traceback
        rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
        rec["traceback"] = traceback.format_exc()[-1500:]
        rec["terminated_reason"] = "exception"
    finally:
        rec["runtime_s"] = round(time.time() - t0, 1)
        try:
            env.close()
        except Exception:
            pass
    return rec


def parse_task_range(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tasks", default="1-40")
    ap.add_argument("--init-idx", type=int, default=0)
    ap.add_argument("--max-decisions", type=int, default=30)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--instructions", default="",
                    help="JSON file mapping task number -> measured instruction")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    instr_map = {}
    if args.instructions and os.path.exists(args.instructions):
        with open(args.instructions, encoding="utf-8") as f:
            instr_map = {int(k): v for k, v in json.load(f).items()}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tasks = parse_task_range(args.tasks)
    policy = ModelPolicy(args.model, args.device)
    print("model=%s tag=%s tasks=%d device=%s" % (args.model, args.tag, len(tasks), args.device), flush=True)

    results = []
    for t in tasks:
        r = run_episode(policy, t, args.init_idx, args.max_decisions, args.verbose,
                        instr_map.get(t))
        results.append(r)
        print("task %2d %-14s success=%-5s decisions=%-3d parse_fail=%-2d invalid=%-2d %s"
              % (t, r["suite"], r["success"], r["decisions"], r["parse_fail"],
                 r["invalid_tool"], r.get("terminated_reason", "")), flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"tag": args.tag, "model": args.model,
                       "init_idx": args.init_idx, "results": results}, f,
                      ensure_ascii=False, indent=1)

    n = len(results)
    ok = sum(1 for r in results if r["success"])
    print("\n=== %s: %d/%d = %.3f ===" % (args.tag, ok, n, ok / max(1, n)), flush=True)
    by_suite = {}
    for r in results:
        s = by_suite.setdefault(r["suite"], [0, 0])
        s[1] += 1
        s[0] += int(r["success"])
    for s, (a, b) in sorted(by_suite.items()):
        print("  %-14s %d/%d = %.3f" % (s, a, b, a / max(1, b)), flush=True)


if __name__ == "__main__":
    main()
