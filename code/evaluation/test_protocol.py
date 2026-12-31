"""Round-trip test: real teacher targets -> rendered protocol -> parse -> execute plan.

Reports, per category:
  parsed        : tool call extracted
  program_ok    : AST evaluation produced robot ops
  blocked       : why it was blocked (and how many)  -> these are the cases the
                  student will hit at inference time, so they must be known.
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen_libero_adapter import (SafeProgram, extract_program,  # noqa: E402
                                 parse_tool_call)

PROC = sys.argv[1] if len(sys.argv) > 1 else \
    r"E:\DSH\workspaces\_kinex\processed_data"

rows = [json.loads(l) for l in open(os.path.join(PROC, "train.jsonl"),
                                    encoding="utf-8")]


def render(call):
    """Render exactly like the Qwen chat template does (incl. ZWSP tags)."""
    parts = ["\n\n<\u200btool_call>\n<function=%s>\n" % call["name"]]
    for k, v in (call["input"] or {}).items():
        if not isinstance(v, str):
            v = json.dumps(v, ensure_ascii=False)
        parts.append("<parameter=%s>\n%s\n</parameter>\n" % (k, v))
    parts.append("</function>\n</\u200btool_call>")
    return "".join(parts)


n_call = n_parsed = 0
n_prog = 0
n_no_prog = 0
blocked = collections.Counter()
op_hist = collections.Counter()
prog_examples = []

for r in rows:
    for call in r["target"].get("tool_calls") or []:
        n_call += 1
        pr = parse_tool_call(render(call))
        if not pr.ok or not pr.calls:
            blocked["parse:%s" % pr.error] += 1
            continue
        n_parsed += 1
        if pr.calls[0].name != call["name"]:
            blocked["name_mismatch"] += 1
            continue
        if call["name"] != "exec":
            continue
        prog = extract_program(pr.calls[0])
        if not prog:
            n_no_prog += 1
            continue
        sp = SafeProgram(prog)
        if sp.ops:
            n_prog += 1
            for o in sp.ops:
                op_hist[o.kind] += 1
            if len(prog_examples) < 4:
                prog_examples.append((prog, [(o.kind, o.args, o.kwargs) for o in sp.ops]))
        else:
            blocked[sp.error or "no_ops"] += 1

print("=" * 70)
print("PROTOCOL + EXECUTION ROUND-TRIP (real teacher targets)")
print("=" * 70)
print("tool calls in train set   : %d" % n_call)
print("parsed as <tool_call>     : %d (%.1f%%)" % (n_parsed, 100.0 * n_parsed / max(1, n_call)))
print("exec with program body    : %d" % n_prog)
print("exec without program body : %d" % n_no_prog)
print("\nrobot ops extracted:", dict(op_hist.most_common()))
print("\nblock reasons (top 15):")
for k, v in blocked.most_common(15):
    print("   %-40s %d" % (k, v))
ok = n_prog
tot = n_prog + sum(v for k, v in blocked.items() if k.startswith("stmt") or k.startswith("eval")
                   or k.startswith("unknown") or k.startswith("needs") or k.startswith("expr"))
print("\nexecutable coverage: %d / %d = %.1f%%" % (ok, max(1, ok + tot), 100.0 * ok / max(1, ok + tot)))
print("\n--- sample programs ---")
for src, ops in prog_examples:
    print("SRC:", src.replace("\n", " ")[:180])
    for o in ops[:5]:
        print("    ", o[0], o[1], o[2])
    print()
