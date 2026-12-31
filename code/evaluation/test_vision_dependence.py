"""Is the SFT model actually USING the image, or emitting a memorized template?

This is acceptance criterion #4 of the project ("improvement from real visual /
manipulation ability, not memorized task templates"). It must be measured, not
asserted.

Three conditions on the SAME scene and instruction, greedy decoding:

  A. real images           (agentview + wrist)
  B. black images          (vision removed, same token shape)
  C. swapped images        (wrist fed as main camera and vice versa)

If the emitted move() coordinate is identical or near-identical across B/C, the
model is not conditioning on pixels -- it has learned a template. If it moves
substantially, vision is genuinely being used.

Also reports the distance from the predicted grasp point to the ACTUAL object
position, which is the operationally meaningful error.
"""
import json
import sys

sys.path.insert(0, "/home/ma-user/eval_code")
sys.path.insert(0, "/home/ma-user/libero_local")

import numpy as np  # noqa: E402

MAXDEC = 3


def coord_of(prog):
    import re
    out = []
    for m in re.finditer(r"move\(\[([-\d.,\s]+)\]", prog or ""):
        try:
            out.append(tuple(float(x) for x in m.group(1).replace(" ", "").split(",")))
        except Exception:
            pass
    return out


def main():
    from PIL import Image
    from eval_libero_npu import ModelPolicy, make_env
    from kinex_libero_env import KinexLibero
    from qwen_libero_adapter import parse_tool_call, extract_program

    model = sys.argv[1]
    task = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    im = json.load(open("/home/ma-user/eval_out/instructions.json"))
    env, t, inits, native, suite = make_env(task, 0)
    kx = KinexLibero(env, task_instruction=im[str(task)], init_state=inits[0])
    kx.settle()
    sim = env.env.sim

    objs = {}
    for n in ("alphabet_soup_1_main", "tomato_sauce_1_main", "basket_1_main"):
        try:
            objs[n] = np.array(sim.data.body_xpos[sim.model.body_name2id(n)],
                               dtype=float)
        except Exception:
            pass
    print("actual bodies:", {k: np.round(v, 3).tolist() for k, v in objs.items()},
          flush=True)

    pair = kx.render_pair()
    real = [Image.fromarray(pair["camera"][::-1]),
            Image.fromarray(pair["camera_wrist"][::-1])]
    black = [Image.new("RGB", real[0].size, (0, 0, 0)),
             Image.new("RGB", real[1].size, (0, 0, 0))]
    swapped = [real[1], real[0]]

    policy = ModelPolicy(model, device="npu:0")
    res = {}
    for name, imgs in (("A_real", real), ("B_black", black), ("C_swapped", swapped)):
        txt = policy.act(imgs, im[str(task)], [])
        pr = parse_tool_call(txt)
        if not pr.ok:
            print("%-10s parse_fail=%s" % (name, pr.error), flush=True)
            res[name] = None
            continue
        prog = extract_program(pr.calls[0])
        cs = coord_of(prog)
        res[name] = cs
        print("%-10s coords=%s | %s" % (name, cs,
                                        (prog or "").replace("\n", "; ")[:130]),
              flush=True)

    # distance from predicted first coord to nearest object
    def near(c):
        best = (1e9, "?")
        for k, v in objs.items():
            d = float(np.linalg.norm(np.array(c) - v))
            if d < best[0]:
                best = (d, k)
        return best

    print()
    for name in ("A_real", "B_black", "C_swapped"):
        cs = res.get(name)
        if not cs:
            continue
        d, which = near(cs[0])
        print("%-10s first_coord=%s nearest=%s dist=%.3f m"
              % (name, np.round(cs[0], 3).tolist(), which, d))

    def diff(a, b):
        ca, cb = res.get(a), res.get(b)
        if not ca or not cb:
            return None
        return float(np.linalg.norm(np.array(ca[0]) - np.array(cb[0])))

    da, db = diff("A_real", "B_black"), diff("A_real", "C_swapped")
    print()
    print("VISION DEPENDENCE  |A-B(black)| = %s m" % ("n/a" if da is None else "%.3f" % da))
    print("                   |A-C(swap)|  = %s m" % ("n/a" if db is None else "%.3f" % db))
    if da is not None and da < 0.01:
        print("=> TEMPLATE: removing the image does not change the action")
    else:
        print("=> VISION-GROUNDED: removing the image changes the action")
    env.close()


if __name__ == "__main__":
    main()
