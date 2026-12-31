"""Does the SFT model's hidden state actually differ between scenes?

The behavioural test (test_vision_dependence.py) showed the emitted xy aim is
identical under blackout and camera swap. Before spending a training run on
localisation supervision, verify at the representation level whether the model's
last hidden state carries scene information at all.

Method: feed N different tasks' first-frame images with the SAME instruction
text, then feed the same image with different instructions, and compare the
hidden state at the final prompt token. If the state is (near) identical across
different scenes, the vision path is effectively dead for this model and adding
a localisation *head* would also fail -- the fix would have to be in training,
not in the loss.

Cosine similarity is reported, plus the norm of the image-token hidden states so
a collapsed visual stream is visible directly.
"""
import json
import sys

sys.path.insert(0, "/home/ma-user/eval_code")
sys.path.insert(0, "/home/ma-user/libero_local")


def main():
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from eval_libero_npu import SYSTEM_PROMPT, TOOL_SCHEMA

    model_path = sys.argv[1]
    proc = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": "npu:0"}).eval()

    im = json.load(open("/home/ma-user/eval_out/instructions.json"))
    # two different tasks that share phrasing but different scenes
    scenes = [(1, "/home/ma-user/eval_out/frame_t1.png"),
              (8, "/home/ma-user/eval_out/frame_t8.png")]
    import os
    if not all(os.path.exists(p) for _, p in scenes):
        print("missing frame dumps; run dump_frames first")
        return

    def state(img_paths, instruction):
        imgs = [Image.open(p).convert("RGB") for p in img_paths]
        content = [{"type": "image", "image": p} for p in img_paths]
        content.append({"type": "text",
                        "text": "Task: %s\n\nDecide the next robot action." % instruction})
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content}]
        prompt = proc.apply_chat_template(
            msgs, tools=TOOL_SCHEMA, tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        inputs = proc(text=[prompt], images=imgs,
                      return_tensors="pt").to("npu:0")
        with torch.inference_mode():
            out = model(**inputs, output_hidden_states=True)
        h = out.hidden_states[-1][0]           # (seq, d)
        m = inputs.get("mm_token_type_ids")
        img_mask = (m[0] == 1) if m is not None else None
        h_last = h[-1].float().cpu().numpy()
        h_img = (h[img_mask].mean(0).float().cpu().numpy()
                 if img_mask is not None and img_mask.any() else None)
        return h_last, h_img

    p1 = [scenes[0][1]]
    p8 = [scenes[1][1]]
    a1, i1 = state(p1, im["1"])
    a8, i8 = state(p8, im["8"])
    b1, j1 = state(p1, im["8"])      # same image, different instruction

    def cos(u, v):
        return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))

    print("final-token hidden state:")
    print("  scene1 vs scene8 (same model, diff image+instr): cos=%.4f" % cos(a1, a8))
    print("  scene1 vs scene1 (same image, diff instr)     : cos=%.4f" % cos(a1, b1))
    if i1 is not None and i8 is not None:
        print("image-token mean state:")
        print("  scene1 vs scene8: cos=%.4f  |norm1|=%.2f |norm8|=%.2f"
              % (cos(i1, i8), np.linalg.norm(i1), np.linalg.norm(i8)))
        print("  rel diff = %.4f"
              % (float(np.linalg.norm(i1 - i8))
                 / (0.5 * (np.linalg.norm(i1) + np.linalg.norm(i8)) + 1e-9)))
    else:
        print("no image-token mask available")


if __name__ == "__main__":
    main()
