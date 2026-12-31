"""Test whether a constant Z offset reconciles Kinex TCP frame with this harness.

Evidence pointing here:
  * `diag_place.py` scripted pick-and-place using OBJECT-CENTRE z succeeds
    (HARNESS_OK, 325/600).
  * Teacher programs use grasp z values 0.575 / 0.540 / 0.510 and all MISS
    (drift = 0.0000); only 0.490 and object-centre hold.
  * => this harness's TCP sits several cm ABOVE the Kinex TCP the teacher's
    coordinates were authored against.

If a single constant dz makes teacher programs grasp and place successfully,
that is a FRAME CALIBRATION correction, not a rewrite of the teacher's policy:
every xyz the teacher emitted is preserved, shifted by one global constant that
is a property of the robot, not of the task.

This prints, for a grid of dz, whether the teacher's own program sequence picks
up the objects and whether the task finally scores success.
"""
import json
import sys

sys.path.insert(0, "/home/ma-user/eval_code")
sys.path.insert(0, "/home/ma-user/libero_local")

import numpy as np  # noqa: E402
from qwen_libero_adapter import SafeProgram  # noqa: E402

BASE = "/path/to/workspace/kinex_astra_qwen_distill"
TASK = int(sys.argv[1]) if len(sys.argv) > 1 else 1
MAXP = int(sys.argv[2]) if len(sys.argv) > 2 else 40


def load_progs(task_num):
    key = "task02/%02d" % task_num
    progs = []
    for name in ("train", "validation", "internal_test"):
        p = "%s/processed_data_d1v2/%s.jsonl" % (BASE, name)
        try:
            fh = open(p)
        except FileNotFoundError:
            continue
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("task") != key:
                continue
            for tc in ((r.get("target") or {}).get("tool_calls") or []):
                py = (tc.get("input") or {}).get("python")
                if py:
                    progs.append((int(r.get("decision_idx") or 0), py))
    # dedupe by decision index (d1v2 stores each decision twice)
    seen, out = set(), []
    for di, py in sorted(progs):
        if di in seen:
            continue
        seen.add(di)
        out.append((di, py))
    return out


class Shifted:
    """Drop-in for KinexLibero that shifts every move() z by a constant."""

    def __init__(self, kx, dz):
        self._kx = kx
        self.dz = dz

    def __getattr__(self, name):
        return getattr(self._kx, name)

    def move_to(self, world_xyz, **kw):
        w = list(world_xyz)
        w[2] += self.dz
        return self._kx.move_to(w, **kw)


def body(sim, name):
    try:
        return np.array(sim.data.body_xpos[sim.model.body_name2id(name)],
                        dtype=float)
    except Exception:
        return None


def run_shift(progs, dz, task_num):
    from eval_libero_npu import make_env
    from kinex_libero_env import KinexLibero

    im = json.load(open("/home/ma-user/eval_out/instructions.json"))
    env, task, inits, native, suite = make_env(task_num, 0)
    kx = KinexLibero(env, task_instruction=im[str(task_num)],
                     init_state=inits[0])
    kx.settle()
    sim = env.env.sim
    sx = Shifted(kx, dz)

    moved = {}
    for obj in ("alphabet_soup_1_main", "tomato_sauce_1_main"):
        b = body(sim, obj)
        if b is not None:
            moved[obj] = b.copy()

    ok = False
    for di, py in progs[:MAXP]:
        sp = SafeProgram(py)
        if sp.error and not sp.ops:
            continue
        sp.run(sx)
        if kx.check_success():
            ok = True
            break

    deltas = {}
    for obj, p0 in moved.items():
        p1 = body(sim, obj)
        if p1 is not None:
            deltas[obj] = float(np.linalg.norm(p1 - p0))
    final = kx.check_success()
    used = kx.used
    env.close()
    return ok or final, used, deltas


def main():
    progs = load_progs(TASK)
    print("task=%d teacher programs=%d" % (TASK, len(progs)), flush=True)
    for dz in (0.0, -0.02, -0.04, -0.05, -0.06, -0.07, -0.08, -0.10):
        succ, used, deltas = run_shift(progs, dz, TASK)
        ds = " ".join("%s=%.3f" % (k.split("_")[0], v)
                      for k, v in deltas.items())
        print("dz=%+.3f success=%-5s used=%-3d %s" % (dz, succ, used, ds),
              flush=True)


if __name__ == "__main__":
    main()
