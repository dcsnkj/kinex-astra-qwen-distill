"""Build localization supervision: where are the target objects, in the image?

This targets the measured failure exactly. The SFT model emits a legal, executed
move() but aims it ~14 cm from the object, and its xy aim does not change when
the camera images are blacked out or swapped (see test_vision_dependence.py).
So the missing ability is *grounding*: mapping pixels to a world xyz.

Ground truth here is legitimate and NOT leakage:
  * positions come from the simulator's object bodies at the decision moment,
    which is exactly what a training label may use;
  * at inference the model receives ONLY the two camera images and the
    instruction -- it must predict the coordinate itself, so this is a
    supervised representation, not an oracle handed to the policy at test time.

Output per sample: the same images/instruction/history as the SFT sample, but the
supervised target becomes a short localisation answer instead of an action
program. Trained as a second objective (auxiliary head over the same model),
per project stage 9.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, "/home/ma-user/eval_code")
sys.path.insert(0, "/home/ma-user/libero_local")

import numpy as np  # noqa: E402

# object body names per LIBERO suite are not uniform; resolve by matching the
# instruction's nouns against the scene's movable bodies at runtime.
MOVEABLE_HINTS = ("_main",)


def bodies(env):
    sim = env.env.sim
    out = {}
    for i in range(sim.model.nbody):
        name = sim.model.body_id2name(i)
        if not name:
            continue
        out[name] = np.array(sim.data.body_xpos[i], dtype=float)
    return out


def pick_targets(all_bodies, instruction):
    """Objects mentioned in the instruction, else all movable bodies."""
    words = [w for w in instruction.lower().replace("-", " ").split()
             if len(w) > 3]
    scored = []
    for name, pos in all_bodies.items():
        if not any(h in name for h in MOVEABLE_HINTS):
            continue
        if "robot" in name or "mount" in name or "base" in name:
            continue
        key = name.lower()
        score = sum(1 for w in words if w[:4] in key)
        scored.append((score, name, pos))
    if not scored:
        return []
    best = max(s for s, _, _ in scored)
    keep = [(n, p) for s, n, p in scored if s == best] if best > 0 else \
           [(n, p) for _, n, p in scored]
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="1-40")
    ap.add_argument("--per-task", type=int, default=1)
    args = ap.parse_args()

    from eval_libero_npu import make_env
    from kinex_libero_env import KinexLibero

    tasks = []
    for part in args.tasks.split(","):
        if "-" in part:
            a, b = part.split("-")
            tasks.extend(range(int(a), int(b) + 1))
        else:
            tasks.append(int(part))

    im = json.load(open("/home/ma-user/eval_out/instructions.json"))
    rows = []
    for t in tasks:
        try:
            env, task, inits, native, suite = make_env(t, 0)
        except Exception as e:
            print("task %d env error: %s" % (t, e), flush=True)
            continue
        kx = KinexLibero(env, task_instruction=im[str(t)], init_state=inits[0])
        kx.settle()
        allb = bodies(env)
        targets = pick_targets(allb, im[str(t)])
        if not targets:
            print("task %d: no target bodies" % t, flush=True)
            env.close()
            continue
        rec = {
            "task": t, "suite": suite,
            "instruction": im[str(t)],
            "objects": [{"name": n, "xyz": [round(float(v), 4) for v in p]}
                        for n, p in targets],
            "tcp": [round(float(v), 4) for v in kx.tcp_pos()],
        }
        rows.append(rec)
        print("task %-3d %-14s %s" % (t, suite,
              ", ".join("%s=%s" % (n, np.round(p, 3).tolist())
                        for n, p in targets)), flush=True)
        env.close()

    with open(args.out, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote %d localisation records -> %s" % (len(rows), args.out))


if __name__ == "__main__":
    main()
