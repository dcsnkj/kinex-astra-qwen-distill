"""Build the ACTION-LEVEL SFT dataset (D1) -- the primary experiment arm.

Rationale (from audit_tool_mix.py):
  44.8% of teacher decisions call only environment-exploration tools
  (read / bash / ls / write / edit / devices). Those tools DO NOT EXIST in the
  LIBERO runtime, so supervising them teaches the student to emit calls that
  can never be executed -> a guaranteed Invalid Tool Call at inference.

  D1 therefore supervises ONLY the decisions that carry a real robot action
  (tool name `exec`, whose payload is a Python control program). Every such
  decision has >=1 observation image, and all 24 training tasks survive.

  Nothing is fabricated: the target is verbatim the teacher's own tool call.

Outputs:
  processed_data_d1/
    train.jsonl / validation.jsonl / internal_test.jsonl / failure_pool.jsonl
    split_manifest.csv / image_index.json / data_statistics.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_sessions import load_episode  # noqa: E402
from build_sft_dataset import build_episode_samples, split_by_task, SUITE  # noqa: E402

ACTION_TOOLS = {"exec"}


def is_action_sample(rec):
    return any(c.get("name") in ACTION_TOOLS
               for c in (rec.get("target") or {}).get("tool_calls") or [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-seed", type=int, default=20261119)
    args = ap.parse_args()

    root = args.release_root
    sdir = os.path.join(root, "sessions")
    rdir = os.path.join(root, "records")
    os.makedirs(args.out_dir, exist_ok=True)

    episodes = []
    for f in sorted(os.listdir(sdir)):
        if not f.endswith(".json"):
            continue
        episodes.append(load_episode(os.path.join(sdir, f),
                                      os.path.join(rdir, f), root))

    ok = [e for e in episodes if e.success]
    bad = [e for e in episodes if not e.success]
    tasks = sorted(set(e.task for e in ok))
    tr, va, te = split_by_task(tasks, args.split_seed)

    def split_of(task):
        if task in va:
            return "validation"
        if task in te:
            return "internal_test"
        return "train"

    buckets = {"train": [], "validation": [], "internal_test": []}
    dropped = 0
    kept_actions = 0
    for ep in ok:
        s = split_of(ep.task)
        for rec in build_episode_samples(ep, root):
            if not is_action_sample(rec):
                dropped += 1
                continue
            rec["split"] = s
            rec["target_design"] = "D1_action_only"
            buckets[s].append(rec)
            kept_actions += 1

    fail_rows = []
    for ep in bad:
        for rec in build_episode_samples(ep, root):
            if not is_action_sample(rec):
                continue
            rec["split"] = "failure_pool"
            rec["target_design"] = "D1_action_only"
            fail_rows.append(rec)

    for name, rows in buckets.items():
        p = os.path.join(args.out_dir, "%s.jsonl" % name)
        with open(p, "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("%-14s %5d samples" % (name, len(rows)))

    p = os.path.join(args.out_dir, "failure_pool.jsonl")
    with open(p, "w", encoding="utf-8") as fo:
        for r in fail_rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("%-14s %5d samples" % ("failure_pool", len(fail_rows)))

    man = os.path.join(args.out_dir, "split_manifest.csv")
    with open(man, "w", encoding="utf-8-sig") as fo:
        fo.write("episode_id,task,seed,split,n_decisions,n_action_decisions,success,suite\n")
        for ep in episodes:
            all_r = build_episode_samples(ep, root)
            n_act = sum(1 for r in all_r if is_action_sample(r))
            fo.write("%s,%s,%s,%s,%d,%d,%s,%s\n" % (
                ep.episode_id, ep.task, ep.seed,
                split_of(ep.task) if ep.success else "failure_pool",
                len(all_r), n_act, ep.success, SUITE.get(ep.task or "", "unknown")))
    print("split_manifest ->", man)

    idx = {}
    for ep in episodes:
        for o in ep.observations:
            for img in o.images:
                rel = os.path.relpath(img, root).replace("\\", "/")
                idx[rel] = {"episode_id": ep.episode_id, "event_index": o.index}
    pi = os.path.join(args.out_dir, "image_index.json")
    with open(pi, "w", encoding="utf-8") as fo:
        json.dump(idx, fo, ensure_ascii=False, indent=1)

    stats = {
        "target_design": "D1_action_only",
        "rationale": ("only decisions whose target tool is `exec` (a real robot "
                      "control program) are supervised; exploration-only calls "
                      "(read/bash/ls/write/edit) do not exist at inference"),
        "release_rev": "cfd43319636672a7dfba9c7cd3a783f7307adee2",
        "episodes_total": len(episodes),
        "episodes_success": len(ok),
        "episodes_failure": len(bad),
        "tasks_success": len(tasks),
        "split_tasks": {"train": len(tr), "validation": len(va),
                        "internal_test": len(te)},
        "samples": {k: len(v) for k, v in buckets.items()},
        "failure_pool_samples": len(fail_rows),
        "dropped_non_action_decisions": dropped,
        "action_samples_total": kept_actions,
        "images_indexed": len(idx),
        "split_seed": args.split_seed,
        "per_suite": {k: dict(collections.Counter(r["suite"] for r in v))
                      for k, v in buckets.items()},
    }
    pj = os.path.join(args.out_dir, "data_statistics.json")
    with open(pj, "w", encoding="utf-8") as fo:
        json.dump(stats, fo, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
