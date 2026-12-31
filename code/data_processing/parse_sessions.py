"""Kinex LIBERO session parser — canonical event extraction.

Single source of truth for turning a Kinex session JSON into a structured
decision chain. Used by build_sft_dataset.py / validate_dataset.py / statistics.py.

Design rules (derived from the actual data, not assumed):
  * One `assistant` message == ONE model decision. Parallel tool calls inside it
    are kept together; they are NOT split into separate samples.
  * Tool calls live at parts[].type == "tool" with keys {name, input}.
  * Images live at parts[].type == "image" with {"src": "../assets/<aa>/<hash>.png"}.
  * `exec` carries {"python": <code>, "description": <str>} — the code is the
    teacher's real program, executed inside the Kinex sandbox.
  * toolResult parts carry {type:"text"|"image", ...}; error flag marks failures.

Nothing here fabricates teacher output. If a field is missing we record None.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

ASSET_PREFIX = "../assets/"


# --------------------------------------------------------------------------- #
# data classes
# --------------------------------------------------------------------------- #
@dataclass
class Decision:
    """One assistant message = one student training target."""
    index: int                       # position in the event stream
    text: str                        # assistant prose (may be empty)
    tool_calls: List[Dict[str, Any]] # [{name, input}]
    n_images_before: int             # observation frames visible BEFORE this turn
    time: Optional[str] = None


@dataclass
class Observation:
    index: int
    text: str
    images: List[str]                # absolute-ish src strings
    error: bool
    error_text: Optional[str]


@dataclass
class Episode:
    episode_id: str
    instruction: str
    native_instruction: Optional[str]
    success: Optional[bool]
    valid: Optional[bool]
    seed: Optional[int]
    steps: Optional[int]
    task: Optional[str]
    case: Optional[str]
    environment: Optional[str]
    system_prompt: str
    decisions: List[Decision] = field(default_factory=list)
    observations: List[Observation] = field(default_factory=list)
    events: int = 0
    n_images: int = 0
    n_errors: int = 0

    def n_tool_calls(self) -> int:
        return sum(len(d.tool_calls) for d in self.decisions)


# --------------------------------------------------------------------------- #
# low-level helpers
# --------------------------------------------------------------------------- #
def _parts(ev: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [p for p in (ev.get("parts") or []) if isinstance(p, dict)]


def resolve_image(src: str, release_root: str) -> str:
    """'../assets/ab/hash.png' -> '<release_root>/assets/ab/hash.png'."""
    if src.startswith(ASSET_PREFIX):
        return os.path.join(release_root, "assets", src[len(ASSET_PREFIX):])
    if src.startswith("assets/"):
        return os.path.join(release_root, src)
    return os.path.join(release_root, "assets", os.path.basename(src))


def is_tool_result_with_error(ev: Dict[str, Any]) -> bool:
    err = ev.get("error")
    return bool(err) and err is not True or err is True  # any truthy


def _error_text(ev: Dict[str, Any]) -> Optional[str]:
    err = ev.get("error")
    if not err:
        return None
    if isinstance(err, str):
        return err
    # sometimes the message lives in a text part
    for p in _parts(ev):
        if p.get("type") == "text" and p.get("text"):
            return p["text"][:400]
    return "error=true"


# --------------------------------------------------------------------------- #
# main parse
# --------------------------------------------------------------------------- #
def parse_session(session: List[Dict[str, Any]], episode_id: str,
                  release_root: str) -> Episode:
    """Convert a raw session event list into an Episode."""
    instruction = ""
    system_prompt = ""
    decisions: List[Decision] = []
    observations: List[Observation] = []
    seen_images = 0

    for i, ev in enumerate(session):
        role = ev.get("role")

        if role == "system":
            system_prompt = "".join(p.get("text") or "" for p in _parts(ev)
                                    if p.get("type") == "text")

        elif role == "user":
            # the first user message is the task instruction; later user turns
            # (if any) are appended as context, never treated as targets.
            txt = "".join(p.get("text") or "" for p in _parts(ev)
                          if p.get("type") == "text")
            if not instruction:
                instruction = txt

        elif role == "assistant":
            prose = "".join(p.get("text") or "" for p in _parts(ev)
                            if p.get("type") == "text")
            calls = []
            for p in _parts(ev):
                if p.get("type") == "tool":
                    calls.append({"name": p.get("name"),
                                  "input": p.get("input") or {}})
            decisions.append(Decision(
                index=i, text=prose, tool_calls=calls,
                n_images_before=seen_images, time=ev.get("timestamp")))

        elif role in ("toolResult", "tool_result"):
            txt = "".join(p.get("text") or "" for p in _parts(ev)
                          if p.get("type") == "text")
            imgs = [p.get("src") for p in _parts(ev)
                    if p.get("type") == "image" and p.get("src")]
            seen_images += len(imgs)
            observations.append(Observation(
                index=i, text=txt,
                images=[resolve_image(s, release_root) for s in imgs],
                error=bool(ev.get("error")),
                error_text=_error_text(ev)))

    ep = Episode(
        episode_id=episode_id,
        instruction=instruction,
        native_instruction=None,
        success=None, valid=None, seed=None, steps=None,
        task=None, case=None, environment=None,
        system_prompt=system_prompt,
        decisions=decisions, observations=observations,
        events=len(session),
        n_images=seen_images,
        n_errors=sum(1 for o in observations if o.error),
    )
    return ep


def attach_metadata(ep: Episode, meta: Dict[str, Any]) -> Episode:
    """Fill outcome/instruction metadata from records/ or episodes.jsonl."""
    ep.success = meta.get("success", ep.success)
    ep.valid = meta.get("valid", ep.valid)
    ep.seed = meta.get("seed", ep.seed)
    ep.steps = meta.get("steps", ep.steps)
    # records/ uses "task_key" ("task02/01"); episodes.jsonl uses "task"
    ep.task = meta.get("task_key") or meta.get("task", ep.task)
    ep.case = meta.get("case", ep.case)
    ep.environment = meta.get("environment", ep.environment)
    # measured instruction wins: the model was conditioned on THIS string
    for key in ("instruction", "measured_instruction"):
        if meta.get(key):
            ep.instruction = meta[key]
            break
    for key in ("native_instruction", "native"):
        if meta.get(key):
            ep.native_instruction = meta[key]
            break
    return ep


def load_episode(session_path: str, record_path: Optional[str],
                 release_root: str) -> Episode:
    eid = os.path.basename(session_path).replace(".json", "")
    with open(session_path, "r", encoding="utf-8") as f:
        session = json.load(f)
    ep = parse_session(session, eid, release_root)
    if record_path and os.path.exists(record_path):
        with open(record_path, "r", encoding="utf-8") as f:
            ep = attach_metadata(ep, json.load(f))
    return ep


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    sp = os.path.join(root, "sessions")
    rp = os.path.join(root, "records")
    eps = sorted(f for f in os.listdir(sp) if f.endswith(".json"))
    tot_d = tot_c = tot_i = 0
    for f in eps:
        e = load_episode(os.path.join(sp, f),
                         os.path.join(rp, f), root)
        tot_d += len(e.decisions)
        tot_c += e.n_tool_calls()
        tot_i += e.n_images
        print("%-34s decisions=%-3d calls=%-3d imgs=%-3d succ=%s"
              % (e.episode_id, len(e.decisions), e.n_tool_calls(),
                 e.n_images, e.success))
    print("TOTAL decisions=%d calls=%d imgs=%d" % (tot_d, tot_c, tot_i))
