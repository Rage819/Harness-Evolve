"""Patch NexAU's chat-completions stream aggregator to also read the ``reasoning`` delta field.

Run by scripts/setup_host_executor.sh with the host executor venv's python. NexAU 0.3.9 collects a
streamed reply's reasoning only from ``delta.reasoning_content``; vLLM 0.32 sends it as
``delta.reasoning`` (it renamed the field, and still accepts ``reasoning_content`` on input). Without the
patch gpt-oss's reasoning is lost from the trace and from the next turn's history. With it, either field
is read, so providers that send ``reasoning_content`` behave as before.

Fails if the anchor is missing, so a NexAU change cannot silently drop the patch.
"""

import py_compile

import nexau.archs.main_sub.execution.llm_caller as mod

MARKER = "# [ahe-chat-reasoning-patch]"
ANCHOR = '            reasoning = delta.get("reasoning_content")\n'
BLOCK = f'            reasoning = delta.get("reasoning_content") or delta.get("reasoning")  {MARKER}\n'

path = mod.__file__
src = open(path, encoding="utf-8").read()
if MARKER in src:
    print(f"chat-reasoning patch already applied: {path}")
else:
    if src.count(ANCHOR) != 1:
        raise SystemExit(f"chat-reasoning patch anchor not found exactly once in {path}")
    open(path, "w", encoding="utf-8").write(src.replace(ANCHOR, BLOCK))
    py_compile.compile(path, doraise=True)
    print(f"chat-reasoning patch applied: {path}")
