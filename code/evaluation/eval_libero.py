"""Closed-loop LIBERO evaluation driver: Base vs SFT, paired and honest.

Runs a real MuJoCo/LIBERO episode, feeds the model the same observation format
used in training, parses the trained <tool_call> protocol, executes the program
through the restricted interpreter, and records the environment's OWN success
signal. No scripted actions ever stand in for the model.

Usage (on the 4090 host):
  python eval_libero.py --model <ckpt> --tag base --tasks 1-40 --seed 0
  python eval_libero.py --model <ckpt> --tag sft  --tasks 1-40 --seed 0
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
sys.path.insert(0, os.environ.get("KINEX_ENV_DIR", "/path/to/gpu_workspace/kinex_libero/env"))

from qwen_libero_adapter import SafeProgram, extract_program, parse_tool_call  # noqa: E402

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
    def __init__(self, model_path, device="cuda:0"):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map={"": device}).eval()
        self.device = device
        self.model_path = model_path

    def build_msgs(self, main_img, wrist_img, instruction, state, history):
        content = [
            {"type": "image"}, {"type": "image"},
            {"type": "text", "text":
             "Task: %s\n\nMeasured state: tcp=%s, aperture=%s, step %s/%s."
             % (instruction, state["tcp"], state["aperture"],
                state["step"], state["budget"])},
        ]
        if history:
            hist = "\n".join("[action] %s" % h for h in history[-6:])
            content.append({"type": "text", "text": "Recent history:\n" + hist})
        content.append({"type": "text", "text": "Decide the next robot action."})
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content}]

    @torch.inference_mode()
    def act(self, main_img, wrist_img, instruction, state, history):
        msgs = self.build_msgs(main_img, wrist_img, instruction, state, history)
        prompt = self.proc.apply_chat_template(
            msgs, tools=TOOL_SCHEMA, tokenize=False, add_generation_prompt=True)
        inputs = self.proc(text=[prompt], images=[main_img, wrist_img],
                           return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
        gen = out[:, inputs["input_ids"].shape[1]:]
        txt = self.proc.batch_decode(gen, skip_special_tokens=True)[0]
        return txt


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


def run_episode(policy, task_num, init_idx, max_decisions, dz, verbose=False):
    from kinex_libero_env import KinexLibero

    env, task, inits, native_instr, suite = make_env(task_num, init_idx)
    rec = {"task": task_num, "suite": suite, "init_idx": init_idx,
           "native_instruction": native_instr,
           "decisions": 0, "invalid_tool": 0, "parse_fail": 0,
           "exec_failed": 0, "success": False, "actions": [],
           "model": getattr(policy, "model_path", "?")}
    t0 = time.time()
    try:
        kx = KinexLibero(env, task_instruction=native_instr,
                         init_state=inits[init_idx % len(inits)])
        kx.frame_offset = np.array([0.0, 0.0, dz])
        kx.settle()
        history = []
        for step in range(max_decisions):
            pair = kx.render_pair()
            main_img = Image.fromarray(pair["camera"][::-1])
            wrist_img = Image.fromarray(pair["camera_wrist"][::-1])
            st = {"tcp": [round(float(v), 3) for v in kx.tcp_pos()],
                  "aperture": round(kx.aperture(), 4),
                  "step": kx.used, "budget": kx.budget}
            txt = policy.act(main_img, wrist_img, native_instr, st, history)
            pr = parse_tool_call(txt)
            rec["decisions"] += 1
            if not pr.ok:
                rec["parse_fail"] += 1
                history.append("PARSE_FAIL")
                if verbose:
                    print("  [%d] parse fail: %s" % (step, txt[:120].replace("\n", " ")))
                # a model that cannot produce a valid call wastes the step; it is
                # NOT substituted with a scripted action.
                if rec["parse_fail"] >= 3:
                    rec["terminated_reason"] = "repeated_parse_failure"
                    break
                continue
            call = pr.calls[0]
            prog = extract_program(call)
            if prog is None:
                rec["invalid_tool"] += 1
                history.append("INVALID_ARGS")
                continue
            sp = SafeProgram(prog)
            if sp.error and not sp.ops:
                rec["invalid_tool"] += 1
                history.append("BLOCKED:%s" % sp.error)
                if verbose:
                    print("  [%d] blocked: %s" % (step, sp.error))
                continue
            summ = sp.run(kx)
            rec["actions"].append({"step": step, "ops": len(sp.ops),
                                   "executed": summ["executed"],
                                   "failed": summ["failed"]})
            if summ["failed"]:
                rec["exec_failed"] += len(summ["failed"])
            history.append("%s(%s ops)" % (call.name, len(sp.ops)))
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
        rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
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
    ap.add_argument("--dz", type=float, default=0.097)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tasks = parse_task_range(args.tasks)
    policy = ModelPolicy(args.model, args.device)
    print("model=%s tag=%s tasks=%d" % (args.model, args.tag, len(tasks)))

    results = []
    for t in tasks:
        r = run_episode(policy, t, args.init_idx, args.max_decisions,
                        args.dz, args.verbose)
        results.append(r)
        print("task %2d %-14s success=%-5s decisions=%-3d parse_fail=%-2d invalid=%-2d %s"
              % (t, r["suite"], r["success"], r["decisions"], r["parse_fail"],
                 r["invalid_tool"], r.get("terminated_reason", "")))
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"tag": args.tag, "model": args.model,
                       "init_idx": args.init_idx, "results": results}, f,
                      ensure_ascii=False, indent=1)

    n = len(results)
    ok = sum(1 for r in results if r["success"])
    print("\n=== %s: %d/%d = %.3f ===" % (args.tag, ok, n, ok / max(1, n)))
    by_suite = {}
    for r in results:
        s = by_suite.setdefault(r["suite"], [0, 0])
        s[1] += 1
        s[0] += int(r["success"])
    for s, (a, b) in sorted(by_suite.items()):
        print("  %-14s %d/%d = %.3f" % (s, a, b, a / max(1, b)))


if __name__ == "__main__":
    main()
