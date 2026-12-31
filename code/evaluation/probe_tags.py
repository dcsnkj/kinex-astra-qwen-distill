"""Probe the EXACT tool_call tag characters the Qwen3.5 template emits.

The template contains a zero-width space inside <tool_call> / </tool_call>
(this is how Qwen3-VL / Qwen3.5 render tool calls). A regex that omits it
silently fails to parse 100% of real outputs, so we must read the template and
derive the tag, never hard-code it.
"""
import json
import os
import sys

MODEL = sys.argv[1]

tp = os.path.join(MODEL, "chat_template.jinja")
src = open(tp, encoding="utf-8").read()

# find every occurrence of a literal 'tool_call' substring and show context
idx = 0
seen = []
while True:
    i = src.find("tool_call", idx)
    if i < 0:
        break
    ctx = src[max(0, i - 12): i + 14]
    seen.append(ctx)
    idx = i + 1

print("=" * 68)
print("TEMPLATE tool_call TAG ANALYSIS")
print("=" * 68)
uniq = {}
for c in seen:
    uniq[c] = uniq.get(c, 0) + 1
for c, n in uniq.items():
    print("%3d x %r" % (n, c))

# character codes around the tag
i = src.find("tool_call")
if i > 0:
    seg = src[i - 3: i + 12]
    print("\nexact segment repr:", repr(seg))
    print("codepoints:", [(ch, hex(ord(ch))) for ch in seg])

# extract the literal opening tag string used in the template
m = re.search(r"'(<[^']*tool_call[^']*>)'", src) if False else None
import re
m = re.search(r"(<[^\s']*tool_call[^\s']*>)", src)
if m:
    tag = m.group(1)
    print("\nLITERAL OPENING TAG:", repr(tag))
    print("codepoints:", [(ch, hex(ord(ch))) for ch in tag])
    open_tag = tag
else:
    open_tag = "<tool_call>"

m2 = re.search(r"(</[^\s']*tool_call[^\s']*>)", src)
if m2:
    close_tag = m2.group(1)
    print("LITERAL CLOSING TAG:", repr(close_tag))
else:
    close_tag = "</tool_call>"

json.dump({"open": open_tag, "close": close_tag},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "tool_call_tags.json"), "w"), ensure_ascii=False, indent=1)
print("\nwrote tool_call_tags.json")
