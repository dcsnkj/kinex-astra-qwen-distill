"""Decisive harness test: does a REAL teacher training target actually move the arm?

With the old adapter every `device('arm','fk',...)` read raised
device_unsupported, so a faithful "perceive then move" program was scored as a
total failure. This test takes genuine training targets verbatim from
processed_data_d1v2 and executes them, reporting executed/reads/failed plus the
resulting TCP displacement. Motion > 1cm proves the harness+adapter can replay
the teacher.
"""
import json
import os
import sys

sys.path.insert(0, "/home/ma-user/eval_code")
sys.path.insert(0, "/home/ma-user/libero_local")

from qwen_libero_adapter import SafeProgram  # noqa: E402

DATA = ("/path/to/workspace/"
        "kinex_astra_qwen_distill/processed_data_d1v2/train.jsonl")
TASK = int(sys.argv[1]) if len(sys.argv) > 1 else 1
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6


def code_of(rec):
    return "\n".join((tc.get("input") or {}).get("python", "")
                     for tc in (rec["target"].get("tool_calls") or []))


def main():
    from eval_libero_npu import make_env
    from kinex_libero_env import KinexLibero
    import numpy as np

    rows = [json.loads(l) for l in open(DATA) if json.loads(l)["task"] == "task02/%02d" % TASK]
    print("rows for task %d: %d" % (TASK, len(rows)))
    if not rows:
        return
    # one row per distinct decision, prefer ones whose program contains move()
    seen, picked = set(), []
    for r in rows:
        c = code_of(r)
        if r["decision_idx"] in seen:
            continue
        if "move(" not in c and "device(" not in c:
            continue
        seen.add(r["decision_idx"])
        picked.append(r)
    picked = sorted(picked, key=lambda r: r["decision_idx"])[:N]

    env, task, inits, native, suite = make_env(TASK, 0)
    kx = KinexLibero(env, task_instruction=native, init_state=inits[0])
    kx.settle()

    for i, r in enumerate(picked):
        p0 = kx.tcp_pos().copy()
        prog = code_of(r)
        sp = SafeProgram(prog)
        summ = sp.run(kx)
        p1 = kx.tcp_pos()
        d = float(np.linalg.norm(p1 - p0))
        has_move = "move(" in prog
        print("[%d] idx=%-3d ops=%-2d executed=%-2d reads=%-2d failed=%-2d "
              "move_in_prog=%-5s tcp_delta=%.4f"
              % (i, r["decision_idx"], len(sp.ops), summ["executed"],
                 summ.get("reads", 0), len(summ["failed"]), has_move, d))
        if summ["failed"]:
            print("      failed:", summ["failed"][:4])
    env.close()


if __name__ == "__main__":
    main()
