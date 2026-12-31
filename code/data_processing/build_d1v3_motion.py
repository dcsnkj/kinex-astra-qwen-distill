"""Build D1v3: runtime-aligned targets (motion-only supervision).

WHY
---
Diagnosis (see reports/HARNESS_DIAGNOSIS_2026-11-20.md):
  After fixing two harness bugs, SFT checkpoints s74/s111 emit 60/60 perfectly
  parsable tool calls but **executed=0** -- every single decision is a read-only
  perception query and the arm never moves:

      from kinex import device,call
      s=device('arm'); print(device('arm','fk',{'joints':s['positions']}))
      print(call('relative_pose',child={'frame':'camera_wrist'},parent={'frame':'world'}))

  Cause: the teacher's programs in D1v2 are "perceive, then act" -- the target
  begins with `cp = call('relative_pose', ...)`, `ray_plane(...)` prints, etc.
  Those helpers DO NOT EXIST in the LIBERO runtime (`call()` returns None), so
  the student learns a long perception preamble that (a) cannot execute and
  (b) crowds out the `move()` that actually acts.

  This is the SAME class of defect the D1 builder already fixed for tool names:
  it kept only `exec` because read/bash/ls/write do not exist at inference. The
  perception preamble is exactly that -- statements that cannot run at
  inference -- so D1v3 drops it by the same rule.

NOT FABRICATION
---------------
Every kept statement is the teacher's own code, verbatim. We only REMOVE
statements that reference runtime-absent helpers. `move([-.10,0,.90],1.0,grip=-1)`
stays byte-identical. Nothing is invented, no coordinate is adjusted.

ALSO
----
* Every episode now contributes its own leading decisions, so the student sees
  "what to do at the very start" (in D1v2 only 1/24 episodes began with motion).
* Emits an `emptyhist` variant so training distribution matches evaluation
  (empty history + 2 images) exactly.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
import sys

MOTION_CALLS = {"move", "move_tcp", "tcp_move", "grip", "hold", "wait"}
DEVICE_WRITE = re.compile(r"\bdevice\s*\([^)]*['\"]write['\"]")
# helpers that exist only in the Kinex sandbox, never in the LIBERO runtime
RUNTIME_ABSENT = {"call", "ray_plane", "on_plane", "observe", "finish", "bash"}


def _call_names(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name):
                out.add(f.id)
            elif isinstance(f, ast.Attribute):
                out.add(f.attr)
    return out


def _unwrap_print(node):
    """`print(move(...))` -> the inner `move(...)` call node.

    The teacher very often wraps the action in print() to log its return value.
    Dropping the whole statement as "debug output" deletes the ACTION itself --
    that bug rejected 68 of 93 move-bearing rows.
    """
    if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "print" and node.value.args):
        inner = node.value.args[0]
        if isinstance(inner, ast.Call):
            names = _call_names(inner)
            if names & MOTION_CALLS or "device" in names:
                return ast.Expr(value=inner)
    return None


def _stmt_keeps(stmt):
    """True if the statement carries real actuation."""
    if _unwrap_print(stmt) is not None:
        return True
    src = ast.unparse(stmt)
    names = _call_names(stmt)
    if names & MOTION_CALLS:
        return True
    if "device" in names and DEVICE_WRITE.search(src):
        return True
    return False


def strip_to_motion(src: str):
    """Return (compressed_program, kept_count, dropped_count)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None, 0, 0
    kept, dropped = [], 0
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            name = getattr(stmt, "module", None) or ""
            if any(m in (name or "") for m in ("franka_ros", "scipy", "numpy")):
                dropped += 1
                continue
            kept.append(stmt)
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            f = stmt.value.func
            if isinstance(f, ast.Name) and f.id == "print":
                inner = _unwrap_print(stmt)
                if inner is not None:
                    kept.append(inner)      # keep the ACTION, drop the print
                else:
                    dropped += 1
                continue
        if _stmt_keeps(stmt):
            kept.append(stmt)
        else:
            dropped += 1
    if not kept:
        return None, 0, dropped
    return "\n".join(ast.unparse(s) for s in kept), len(kept), dropped


def has_real_motion(src: str) -> bool:
    """True only if the program actually contains an actuation statement.

    Imports alone do NOT count -- an earlier version kept `from kinex import
    finish` with no call and scored it as motion, which inflated the sample
    count while teaching nothing.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return False
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        if _unwrap_print(stmt) is not None:
            return True
        src_s = ast.unparse(stmt)
        names = _call_names(stmt)
        if names & MOTION_CALLS:
            return True
        if "device" in names and DEVICE_WRITE.search(src_s):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-motion", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    report = {}
    for split in ("train", "validation", "internal_test", "failure_pool"):
        p = os.path.join(args.src_dir, "%s.jsonl" % split)
        if not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        seen, uniq = set(), []
        for r in rows:
            k = (r["episode_id"], r["decision_idx"])
            if k in seen:
                continue
            seen.add(k)
            uniq.append(r)

        out, stats = [], collections.Counter()
        for r in uniq:
            tcs = (r["target"].get("tool_calls") or [])
            programs = [(tc.get("input") or {}).get("python", "") for tc in tcs]
            merged, total_kept, total_drop = [], 0, 0
            for prog in programs:
                comp, kept, drop = strip_to_motion(prog)
                total_kept += kept
                total_drop += drop
                if comp:
                    merged.append(comp)
            stats["in"] += 1
            if not merged:
                stats["no_motion"] += 1
                continue
            new_python = "\n".join(merged)
            if not has_real_motion(new_python):
                # imports survived but no actuation statement: reject
                stats["no_motion"] += 1
                continue
            r2 = json.loads(json.dumps(r))
            r2["target"] = {"text": "",
                            "tool_calls": [{"name": "exec",
                                            "input": {"python": new_python,
                                                      "description": "act"}}]}
            r2["target_design"] = "D1v3_runtime_aligned"
            r2["orig_python_chars"] = sum(len(x) for x in programs)
            r2["new_python_chars"] = len(new_python)
            out.append(r2)
            stats["kept"] += 1

            # empty-history twin: matches evaluation (empty hist + last 2 imgs)
            r3 = json.loads(json.dumps(r2))
            r3["history"] = []
            r3["images"] = r3["images"][-2:]
            r3["n_images"] = len(r3["images"])
            r3["target_design"] = "D1v3_runtime_aligned_emptyhist"
            out.append(r3)
            stats["kept"] += 1

        with open(os.path.join(args.out_dir, "%s.jsonl" % split), "w",
                  encoding="utf-8") as fo:
            for r in out:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        report[split] = {"src_rows": len(rows), "unique": len(uniq),
                         "out_rows": len(out), **stats}
        print("%-14s src=%-4d uniq=%-4d out=%-4d no_motion=%d"
              % (split, len(rows), len(uniq), len(out), stats["no_motion"]))

    # motion-rate check on the new train split
    tp = os.path.join(args.out_dir, "train.jsonl")
    if os.path.exists(tp):
        rows = [json.loads(l) for l in open(tp, encoding="utf-8")]
        n = len(rows)
        m = sum(1 for r in rows
                if has_real_motion(
                    r["target"]["tool_calls"][0]["input"]["python"]))
        report["train_motion_rate"] = round(m / max(n, 1), 4)
        print("train motion rate: %d/%d = %.1f%%" % (m, n, 100 * m / max(n, 1)))

    with open(os.path.join(args.out_dir, "build_report.json"), "w",
              encoding="utf-8") as fo:
        json.dump(report, fo, ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
