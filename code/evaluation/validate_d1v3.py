"""Validate D1v3 targets against the real LIBERO harness.

For a sample of training targets, execute each one and report whether the arm
actually moved (TCP displacement) and whether anything failed. This is the gate
that the D1v2 pipeline never had: it only checked that a tool call parsed, never
that it moved the robot.
"""
import json
import sys

sys.path.insert(0, "/home/ma-user/eval_code")
sys.path.insert(0, "/home/ma-user/libero_local")

from qwen_libero_adapter import SafeProgram  # noqa: E402

DATA = ("/path/to/workspace/"
        "kinex_astra_qwen_distill/processed_data_d1v3/train.jsonl")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8


def main():
    import numpy as np
    from eval_libero_npu import make_env
    from kinex_libero_env import KinexLibero

    rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    rows = [r for r in rows if r["target_design"] == "D1v3_runtime_aligned"]
    print("train rows:", len(rows))

    # group by task so we open each env once
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)

    ok = fail = 0
    deltas = []
    for task, rs in sorted(by_task.items())[:4]:
        t = int(task.split("/")[-1])
        try:
            env, _, inits, native, _ = make_env(t, 0)
        except Exception as e:
            print("task %d env error: %s" % (t, e))
            continue
        kx = KinexLibero(env, task_instruction=native, init_state=inits[0])
        kx.settle()
        for r in rs[:N]:
            prog = r["target"]["tool_calls"][0]["input"]["python"]
            p0 = kx.tcp_pos().copy()
            sp = SafeProgram(prog)
            s = sp.run(kx)
            d = float(np.linalg.norm(kx.tcp_pos() - p0))
            if s["executed"] > 0 and not s["failed"]:
                ok += 1
            else:
                fail += 1
                if fail <= 3:
                    print("  FAIL idx=%s exec=%d reads=%d failed=%s prog=%s"
                          % (r["decision_idx"], s["executed"], s.get("reads", 0),
                             s["failed"][:2], prog[-120:].replace("\n", " ")))
            deltas.append(d)
        env.close()

    print("executable OK: %d, FAIL: %d" % (ok, fail))
    if deltas:
        print("tcp_delta: min=%.4f median=%.4f max=%.4f  moved(>1cm)=%d/%d"
              % (min(deltas), sorted(deltas)[len(deltas) // 2], max(deltas),
                 sum(1 for d in deltas if d > 0.01), len(deltas)))


if __name__ == "__main__":
    main()
