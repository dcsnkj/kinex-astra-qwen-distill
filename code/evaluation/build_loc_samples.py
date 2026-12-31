"""Stage 9 (visual auxiliary supervision): turn the localisation GT into
supervised samples in the SAME multimodal format the SFT model already uses.

Rationale -- this is aimed at a measured defect, not a hunch:
  * D1v3 SFT emits legal, executed move() calls (50/50, zero failures) but aims
    ~14 cm from the object.
  * test_vision_dependence.py shows the xy aim does not change when the two
    camera images are blacked out OR swapped, so the action head is not reading
    the pixels.
  * D1v3 has only 258 samples over 24 tasks; there is not enough signal to learn
    pixels -> world xyz from action targets alone.

So we add a second, cheap objective on the same model: given the two camera
images and the instruction, name the target object and predict its world xyz.

Ground truth is legitimate: object body positions from the simulator AT the
decision moment are training labels. At inference the model still gets only the
images and instruction -- nothing is injected into the policy at test time, so
this is supervision, not an oracle.

Format matches the SFT chat template exactly (same SYSTEM_PROMPT, same tool
schema, same image slots), so the two objectives can share one training loop.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, "/home/ma-user/eval_code")
sys.path.insert(0, "/home/ma-user/libero_local")

LOC_SYS = (
    "You are a robot vision module. Look at the images and report where the "
    "task's target object is, in metres, in the robot's world frame."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loc-gt", required=True)
    ap.add_argument("--sft-train", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", default="1-40")
    args = ap.parse_args()

    tasks = []
    for part in args.tasks.split(","):
        if "-" in part:
            a, b = part.split("-")
            tasks.extend(range(int(a), int(b) + 1))
        else:
            tasks.append(int(part))
    keep = set(tasks)

    gt = [json.loads(l) for l in open(args.loc_gt, encoding="utf-8")]
    gt = [g for g in gt if g["task"] in keep]
    print("localisation records kept: %d" % len(gt))

    # Reuse the exact image paths from real SFT samples of the same task, so
    # every localisation sample is grounded in a genuine first-person frame --
    # never a spectator view and never a future frame.
    first_img = {}
    for line in open(args.sft_train, encoding="utf-8"):
        r = json.loads(line)
        t = int(r["task"].split("/")[-1])
        if t not in first_img and r.get("images"):
            first_img[t] = r["images"][-2:]

    os.makedirs(args.out_dir, exist_ok=True)
    out = []
    skipped = 0
    for g in gt:
        imgs = first_img.get(g["task"])
        if not imgs:
            skipped += 1
            continue
        objs = g["objects"]
        if not objs:
            skipped += 1
            continue
        lines = []
        for o in objs[:2]:
            lines.append("%s at [%.3f, %.3f, %.3f]" % (
                o["name"].replace("_main", "").replace("_", " "),
                o["xyz"][0], o["xyz"][1], o["xyz"][2]))
        answer = "; ".join(lines)
        out.append({
            "task": "task02/%02d" % g["task"],
            "suite": g["suite"],
            "instruction": g["instruction"],
            "images": imgs,
            "n_images": len(imgs),
            "history": [],
            "system": LOC_SYS,
            "target": answer,
            "target_kind": "localisation",
            "objects": objs,
        })

    p = os.path.join(args.out_dir, "localisation.jsonl")
    with open(p, "w", encoding="utf-8") as fo:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote %d localisation samples (skipped %d) -> %s"
          % (len(out), skipped, p))
    for r in out[:3]:
        print("  %-12s %s -> %s" % (r["task"], r["instruction"][:44], r["target"]))


if __name__ == "__main__":
    main()
