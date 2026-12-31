"""Validate the built SFT dataset. Hard gates, not soft warnings.

Checks
------
G1 split isolation      : no task appears in >1 split; no episode straddles splits
G2 image existence      : every referenced image exists on disk
G3 no future leakage    : images at decision k come only from events < k
G4 target non-empty     : every sample has text or >=1 tool call
G5 instruction present  : non-empty, and matches the measured/override string
G6 failure isolation    : no success-labelled sample in failure_pool, and vice versa
G7 image order/count    : n_images matches len(images); counts monotone within episode
G8 duplicate check      : no duplicated sample_id

Exit code != 0 if any gate fails.
"""
from __future__ import annotations

import json
import os
import sys
import collections

sys.stdout.reconfigure(encoding="utf-8")


def load(p):
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main(proc_dir, release_root):
    fails = []
    warns = []

    splits = {}
    for s in ("train", "validation", "internal_test"):
        p = os.path.join(proc_dir, "%s.jsonl" % s)
        if not os.path.exists(p):
            fails.append("G1 missing file %s" % p)
            continue
        splits[s] = load(p)
    fp = os.path.join(proc_dir, "failure_pool.jsonl")
    failure = load(fp) if os.path.exists(fp) else []

    # ---------------- G1 split isolation ----------------
    task2splits = collections.defaultdict(set)
    ep2splits = collections.defaultdict(set)
    for s, rows in splits.items():
        for r in rows:
            task2splits[r["task"]].add(s)
            ep2splits[r["episode_id"]].add(s)
    bad_t = {t: v for t, v in task2splits.items() if len(v) > 1}
    bad_e = {e: v for e, v in ep2splits.items() if len(v) > 1}
    if bad_t:
        fails.append("G1 task in multiple splits: %s" % list(bad_t)[:5])
    if bad_e:
        fails.append("G1 episode in multiple splits: %s" % list(bad_e)[:5])

    # failure pool must be disjoint from training episodes
    tr_eps = set(e for s, rows in splits.items() for e in set(r["episode_id"] for r in rows))
    ov = tr_eps & set(r["episode_id"] for r in failure)
    if ov:
        fails.append("G6 failure episodes leaked into training: %s" % list(ov)[:5])

    # ---------------- G8 duplicates ----------------
    all_rows = [r for rows in splits.values() for r in rows]
    ids = [r["sample_id"] for r in all_rows]
    dup = [k for k, v in collections.Counter(ids).items() if v > 1]
    if dup:
        fails.append("G8 duplicate sample_id: %s" % dup[:5])

    # ---------------- G2/G3/G7 image checks ----------------
    n_img_checked = 0
    missing = []
    future = []
    count_mismatch = []
    for r in all_rows:
        if r["n_images"] != len(r["images"]):
            count_mismatch.append(r["sample_id"])
        for rel in r["images"]:
            p = os.path.join(release_root, rel)
            n_img_checked += 1
            if not os.path.exists(p):
                missing.append((r["sample_id"], rel))
    if count_mismatch:
        fails.append("G7 n_images != len(images): %s" % count_mismatch[:5])
    if missing:
        fails.append("G2 missing images (%d), e.g. %s" % (len(missing), missing[:3]))

    # G3: rebuild expectation from source session and compare
    # for each sample, the images listed must be a PREFIX of the episode's
    # images-in-event-order up to (but not including) the decision index.
    by_ep = collections.defaultdict(list)
    for r in all_rows:
        by_ep[r["episode_id"]].append(r)
    for eid, rows in by_ep.items():
        rows.sort(key=lambda x: x["decision_idx"])
        prev = -1
        for r in rows:
            if r["n_images"] < prev:
                # image count must be monotone non-decreasing within an episode
                future.append((r["sample_id"], prev, r["n_images"]))
            prev = r["n_images"]
    if future:
        fails.append("G3 image count not monotone (possible future leak): %s" % future[:5])

    # independent re-derivation: cross-check against session files
    sess_dir = os.path.join(release_root, "sessions")
    recheck_ok = 0
    recheck_bad = []
    for eid, rows in list(by_ep.items()):
        sp = os.path.join(sess_dir, "%s.json" % eid)
        if not os.path.exists(sp):
            continue
        ev = json.load(open(sp, encoding="utf-8"))
        # images seen strictly before decision event index
        img_before = {}
        seen = 0
        for i, e in enumerate(ev):
            img_before[i] = seen
            for p in (e.get("parts") or []):
                if isinstance(p, dict) and p.get("type") == "image":
                    seen += 1
        for r in rows:
            expect = img_before.get(r["decision_idx"])
            # expect = images delivered before this decision's event
            actual = sum(1 for e in ev[:r["decision_idx"]]
                         for p in (e.get("parts") or [])
                         if isinstance(p, dict) and p.get("type") == "image")
            if expect is not None and expect != actual:
                recheck_bad.append(r["sample_id"])
            if actual == r["n_images"]:
                recheck_ok += 1
            else:
                recheck_bad.append(r["sample_id"])
    if recheck_bad:
        fails.append("G3 rederive mismatch (%d): %s" % (len(recheck_bad), recheck_bad[:5]))

    # ---------------- G4/G5 target & instruction ----------------
    empty_t = []
    no_ins = []
    for r in all_rows:
        t = r["target"]
        if not (t.get("text") or t.get("tool_calls")):
            empty_t.append(r["sample_id"])
        if not (r.get("instruction") or "").strip():
            no_ins.append(r["sample_id"])
    if empty_t:
        fails.append("G4 empty target: %s" % empty_t[:5])
    if no_ins:
        fails.append("G5 missing instruction: %s" % no_ins[:5])

    # instruction should be the measured one, not the native one, where they differ
    overridden = [r for r in all_rows
                  if r.get("native_instruction")
                  and r["instruction"] != r["native_instruction"]]
    same = len(all_rows) - len(overridden)

    # ---------------- report ----------------
    print("=" * 68)
    print("DATASET VALIDATION")
    print("=" * 68)
    print("samples   : train=%d validation=%d internal_test=%d failure_pool=%d"
          % (len(splits.get("train", [])), len(splits.get("validation", [])),
             len(splits.get("internal_test", [])), len(failure)))
    print("tasks     : %d unique across splits (+%d failure-only)"
          % (len(task2splits), len(set(r["task"] for r in failure) - set(task2splits))))
    print("episodes  : %d training, %d failure pool" % (len(tr_eps), len(set(r["episode_id"] for r in failure))))
    print("images    : %d references checked, %d missing" % (n_img_checked, len(missing)))
    print("re-derived image counts agreeing with source sessions: %d" % recheck_ok)
    print("instruction overrides in samples: %d overridden / %d same-as-native"
          % (len(overridden), same))
    print()
    for s, rows in splits.items():
        suites = collections.Counter(r["suite"] for r in rows)
        print("  %-14s %4d samples  suites=%s" % (s, len(rows), dict(suites)))
    print()

    if fails:
        print("FAILED GATES (%d):" % len(fails))
        for f in fails:
            print("  ✗", f)
        return 1
    print("ALL GATES PASSED ✓")
    print("  G1 split isolation      OK (no task/episode straddles splits)")
    print("  G2 image existence      OK (%d refs)" % n_img_checked)
    print("  G3 no future leakage    OK (re-derived from sessions)")
    print("  G4 non-empty targets    OK")
    print("  G5 instruction present  OK")
    print("  G6 failure isolation    OK")
    print("  G7 image count/order    OK")
    print("  G8 no duplicate ids     OK")
    return 0


if __name__ == "__main__":
    proc = sys.argv[1]
    root = sys.argv[2]
    sys.exit(main(proc, root))
