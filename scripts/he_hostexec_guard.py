#!/usr/bin/env python3
"""Refuse a harness whose Python code would act on the host when the executor runs host-side.

    python scripts/he_hostexec_guard.py <workspace dir> [<workspace dir> ...]

With the host-side executor (scripts/he_nexau_host_agent.py) the harness's tools and middleware run in
the NexAU process on the GPU node; only the task environment is in the E2B sandbox. Harness code must
reach the task environment through the sandbox API (agent_state.get_sandbox(), sandbox.execute_bash,
...). Code that starts local processes, opens local files or the network would act on the NSCC node
instead of the sandbox, silently and outside any isolation. Scans every .py file of the workspace
except skill folders (skill scripts are uploaded to and run inside the sandbox) and start.py (a local
debug entry point nexau-harbor never runs). Prints each hit; exits 1 if there is any, so pbs/vllm_eval.pbs
stops before it starts the model server.
"""

import re
import sys
from pathlib import Path

PATTERNS = {
    "local process": r"\bimport\s+(subprocess|pty|pexpect|multiprocessing)\b|\bfrom\s+(subprocess|pty|pexpect)\s+import"
                     r"|\bos\.(system|popen|exec\w*|spawn\w*|fork)\s*\(|\bPopen\s*\(|asyncio\.create_subprocess",
    "local file write/delete": r"\bopen\s*\([^)]*['\"][wax]\+?b?['\"]|\.write_text\s*\(|\.write_bytes\s*\(|\bos\.(remove|unlink|rmdir|rename|replace|makedirs|mkdir)\s*\("
                               r"|\bshutil\.(rmtree|move|copy\w*)\s*\(",
    "local file read": r"\bopen\s*\(|\.read_text\s*\(|\.read_bytes\s*\(|\bos\.(listdir|walk|scandir)\s*\(|\bglob\.glob\s*\(",
    "environment": r"\bos\.environ\b|\bos\.getenv\s*\(",
    "network": r"\bimport\s+(socket|requests|httpx|aiohttp|urllib3)\b|\bfrom\s+(socket|requests|httpx|aiohttp|urllib)\b"
               r"|\burllib\.request\b",
}


def scan(ws: Path) -> list[str]:
    hits = []
    for f in sorted(ws.rglob("*.py")):
        rel = f.relative_to(ws)
        if rel.parts[0] == "skills" or rel.name == "start.py" or "__pycache__" in rel.parts:
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            code = line.split("#", 1)[0]
            for kind, pat in PATTERNS.items():
                if re.search(pat, code):
                    hits.append(f"{rel}:{n}: {kind}: {line.strip()[:160]}")
    return hits


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bad = 0
    for arg in sys.argv[1:]:
        hits = scan(Path(arg))
        print(f"{arg}: {len(hits)} host-side access hit(s)")
        for h in hits:
            print("  " + h)
        bad += bool(hits)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
