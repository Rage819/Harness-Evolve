"""Patch NexAU's E2BSandbox so its default command user can be set from the environment.

Run by scripts/setup_host_executor.sh with the host executor venv's python. When the NexAU executor runs
on the host (scripts/he_nexau_host_agent.py) its shell tool reaches the task sandbox through E2BSandbox,
which runs commands as E2B's unprivileged ``user``; the in-sandbox agent runs everything as root (harbor
execs as root). With this patch ``NEXAU_E2B_DEFAULT_USER=root`` keeps the two the same. Unset, the
default stays ``user``.

Fails if the anchor is missing, so a NexAU change cannot silently drop the patch.
"""

import os
import py_compile

import nexau.archs.sandbox.e2b_sandbox as mod

MARKER = "# [ahe-default-user-patch]"
ANCHOR = '    default_user: str = field(default="user")\n'
BLOCK = ('    default_user: str = field(default_factory=lambda: os.getenv("NEXAU_E2B_DEFAULT_USER", "user"))'
         f'  {MARKER}\n')

path = mod.__file__
src = open(path, encoding="utf-8").read()
if MARKER in src:
    print(f"default-user patch already applied: {path}")
else:
    if src.count(ANCHOR) != 1:
        raise SystemExit(f"default-user patch anchor not found exactly once in {path}")
    if "\nimport os\n" not in src:
        raise SystemExit(f"{path} does not import os at module level")
    open(path, "w", encoding="utf-8").write(src.replace(ANCHOR, BLOCK))
    py_compile.compile(path, doraise=True)
    print(f"default-user patch applied: {path}")
