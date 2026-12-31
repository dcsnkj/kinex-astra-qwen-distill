"""Build the multimodal SFT dataset from parsed Kinex LIBERO episodes.

Outputs one JSONL row per assistant decision (the real model decision boundary).

Row schema
----------
{
  "sample_id":   "<episode_id>#<decision_idx>",
  "episode_id":  "...",
  "case", "environment", "task", "seed", "suite",
  "instruction": <measured/override version the teacher actually saw>,
  "native_instruction": <original BDDL>,
  "decision_idx": int,
  "images": [relative paths, ORDER PRESERVED, only frames visible at decision time],
  "n_images": int,
  "history": [ {role, text|tool_call} ... ]   # prior turns, text only for compactness
  "target": {
      "text": str,
      "tool_calls": [{name, input}],
  },
  "episode_outcome": "success" | "failure",
  "had_error_before": bool,      # whether a tool error already occurred (recovery signal)
  "source": {...}
}

Key discipline
--------------
* Only SUCCESS episodes are emitted as positive training targets by default.
  Failure episodes are exported separately for later critic/error-recovery work.
* Images are NEVER taken from the future: only frames delivered by toolResults
  that occur BEFORE the decision.
* The instruction is the measured (overridden) one, because that is what
  conditioned the teacher. Using the native BDDL string would create a train/test
  mismatch (see data_audit §4).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_sessions import load_episode  # noqa: E402

SUITE = {}
for _i in range(1, 41):
    if _i <= 10:
        SUITE["task02/%02d" % _i] = "libero_10"
    elif _i <= 20:
        SUITE["task02/%02d" % _i] = "libero_spatial"
    elif _i <= 30:
        SUITE["task02/%02d" % _i] = "libero_object"
    else:
        SUITE["task02/%02d" % _i] = "libero_goal"


def rel_asset(path: str, release_root: str) -> str:
    """Normalise to a path relative to release_root (stable across machines)."""
    p = os.path.abspath(path)
    r = os.path.abspath(release_root)
    if p.startswith(r + os.sep):
        return p[len(r) + 1:].replace("\\", "/")
    return os.path.basename(path)


def build_episode_samples(ep, release_root: str):
    """Yield one sample per decision, with correctly-scoped history/images."""
    # Index observations by the event position so we can attach "visible so far"
    obs_after = {}       # decision.index -> list of Observation seen before it
    seen = []
    obs_by_index = {o.index: o for o in ep.observations}
    samples = []

    for d in ep.decisions:
        visible = [o for o in ep.observations if o.index < d.index]
        images = []
        for o in visible:
            images.extend(o.images)

        history = []
        for o in visible:
            if o.text:
                history.append({"role": "tool_result", "text": o.text[:4000]})
        # prior assistant decisions (tool calls only, keep it textual)
        for pd in ep.decisions:
            if pd.index >= d.index:
                break
            for tc in pd.tool_calls:
                history.append({"role": "assistant_tool_call",
                                "name": tc["name"],
                                "input": tc["input"]})

        rec = {
            "sample_id": "%s#%03d" % (ep.episode_id, d.index),
            "episode_id": ep.episode_id,
            "case": ep.case,
            "environment": ep.environment,
            "task": ep.task,
            "seed": ep.seed,
            "suite": SUITE.get(ep.task or "", "unknown"),
            "instruction": ep.instruction,
            "native_instruction": ep.native_instruction,
            "decision_idx": d.index,
            "images": [rel_asset(p, release_root) for p in images],
            "n_images": len(images),
            "history": history,
            "target": {
                "text": d.text,
                "tool_calls": d.tool_calls,
            },
            "episode_outcome": "success" if ep.success else "failure",
            "had_error_before": any(o.error for o in visible),
            "source": {
                "dataset": "stacx-lab/kinex-benchmark-release",
                "rev": "cfd43319636672a7dfba9c7cd3a783f7307adee2",
                "session": "sessions/%s.json" % ep.episode_id,
                "record": "records/%s.json" % ep.episode_id,
            },
        }
        samples.append(rec)
    return samples


def split_by_task(tasks, seed=20261119):
    """Deterministic task-grouped split: 28/6/6 of the 40 LIBERO tasks."""
    import random
    ts = sorted(tasks)
    rng = random.Random(seed)
    rng.shuffle(ts)
    n = len(ts)
    n_val = max(1, round(n * 0.15))
    n_test = max(1, round(n * 0.15))
    val = set(ts[:n_val])
    test = set(ts[n_val:n_val + n_test])
    train = set(ts[n_val + n_test:])
    return train, val, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-seed", type=int, default=20261119)
    ap.add_argument("--include-failure-targets", action="store_true",
                    help="emit failure-episode decisions as targets (NOT for main SFT)")
    args = ap.parse_args()

    root = args.release_root
    sdir = os.path.join(root, "sessions")
    rdir = os.path.join(root, "records")
    os.makedirs(args.out_dir, exist_ok=True)

    episodes = []
    for f in sorted(os.listdir(sdir)):
        if not f.endswith(".json"):
            continue
        ep = load_episode(os.path.join(sdir, f), os.path.join(rdir, f), root)
        episodes.append(ep)

    ok_eps = [e for e in episodes if e.success]
    bad_eps = [e for e in episodes if not e.success]
    tasks = sorted(set(e.task for e in ok_eps))
    train_t, val_t, test_t = split_by_task(tasks, args.split_seed)

    def split_of(task):
        if task in val_t:
            return "validation"
        if task in test_t:
            return "internal_test"
        return "train"

    buckets = {"train": [], "validation": [], "internal_test": []}
    for ep in ok_eps:
        s = split_of(ep.task)
        for rec in build_episode_samples(ep, root):
            rec["split"] = s
            buckets[s].append(rec)

    # failure episodes -> separate file, never in train
    fail_rows = []
    for ep in bad_eps:
        for rec in build_episode_samples(ep, root):
            rec["split"] = "failure_pool"
            fail_rows.append(rec)

    for name, rows in buckets.items():
        p = os.path.join(args.out_dir, "%s.jsonl" % name)
        with open(p, "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("%-14s %5d samples -> %s" % (name, len(rows), p))

    if fail_rows:
        p = os.path.join(args.out_dir, "failure_pool.jsonl")
        with open(p, "w", encoding="utf-8") as fo:
            for r in fail_rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("%-14s %5d samples -> %s" % ("failure_pool", len(fail_rows), p))

    # split manifest
    man = os.path.join(args.out_dir, "split_manifest.csv")
    with open(man, "w", encoding="utf-8-sig") as fo:
        fo.write("episode_id,task,seed,split,n_decisions,success,suite\n")
        for ep in episodes:
            fo.write("%s,%s,%s,%s,%d,%s,%s\n" % (
                ep.episode_id, ep.task, ep.seed,
                split_of(ep.task) if ep.success else "failure_pool",
                len(ep.decisions), ep.success, SUITE.get(ep.task or "", "unknown")))
    print("split_manifest ->", man)

    # image index
    idx = {}
    for ep in episodes:
        for o in ep.observations:
            for img in o.images:
                idx[rel_asset(img, root)] = {
                    "episode_id": ep.episode_id,
                    "event_index": o.index,
                }
    pi = os.path.join(args.out_dir, "image_index.json")
    with open(pi, "w", encoding="utf-8") as fo:
        json.dump(idx, fo, ensure_ascii=False, indent=1)
    print("image_index ->", pi, "(%d images)" % len(idx))

    # stats
    stats = {
        "release_rev": "cfd43319636672a7dfba9c7cd3a783f7307adee2",
        "episodes_total": len(episodes),
        "episodes_success": len(ok_eps),
        "episodes_failure": len(bad_eps),
        "tasks_success": len(tasks),
        "split_tasks": {"train": len(train_t), "validation": len(val_t),
                        "internal_test": len(test_t)},
        "samples": {k: len(v) for k, v in buckets.items()},
        "failure_pool_samples": len(fail_rows),
        "images_indexed": len(idx),
        "split_seed": args.split_seed,
    }
    pj = os.path.join(args.out_dir, "data_statistics.json")
    with open(pj, "w", encoding="utf-8") as fo:
        json.dump(stats, fo, ensure_ascii=False, indent=2)
    print("data_statistics ->", pj)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
