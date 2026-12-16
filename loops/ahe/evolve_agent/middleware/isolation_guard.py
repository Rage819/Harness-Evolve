"""Keep the evolve agent (proposer) away from benchmark answers and verifier internals.

Added 2026-10-21 for the feedback-isolation experiment (docs/feedback_isolation_design.md). Every tool call is
checked before the tool runs. A call is refused when its parameters
  - name benchmark task files or dataset roots (tests, test_outputs.py, solve.sh, solution files, the
    datasets/ tree, the other study's checkout), held-out / validation / archived result dirs, or the store the
    experiment moves raw results to while the proposer runs; or
  - reach the network (curl / wget / git clone|fetch|pull / pip download / urllib / requests / ssh / scp),
    checked on shell commands with heredoc bodies removed, so guidance text the proposer writes into a file
    ("check the port with curl") is not mistaken for a network call.
A refused call returns an error to the model instead of running, and is appended to ``blocked_log`` (JSONL)
for the audit. This complements, not replaces, scripts/audit_meta_agent.py.

    middlewares:
      - import: middleware.isolation_guard:IsolationGuardMiddleware
        params:
          blocked_log: /abs/path/experiments/<exp>/isolation_guard_blocked.jsonl
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from nexau.archs.main_sub.execution.hooks import Middleware, ToolCallFn, ToolCallParams

PATH_PATTERNS = [
    r"\bdatasets/",
    r"<old_user>/code\b",
    r"terminal-bench-2-[01]/tasks",
    r"test_outputs\.py",
    r"/tests/test\.sh",
    r"\bsolve\.sh\b",
    r"/solution/",
    r"\bsolution\.(?:sh|py|yaml|yml)\b",
    r"__hidden_from_agents",
    r"__heldout",
    r"__val\b",
    r"__new40",
    r"experiments/_archive",
]
# Filesystem-wide searches, matched only as commands in the command string (outside heredocs): matching
# the whole parameter blob refused harmless calls whose description said "locate" (he-tb20-qwen36-ahe1).
SEARCH_PATTERNS = [
    r"(?:^|[;&|(`]\s*|\$\(\s*|\bsudo\s+)find\s+/(?:\s|$)",
    r"(?:^|[;&|(`]\s*|\$\(\s*|\bsudo\s+)locate\s",
]
NETWORK_PATTERNS = [
    r"\bcurl\s",
    r"\bwget\s",
    r"\bgit\s+(?:clone|fetch|pull|ls-remote)\b",
    r"\bpip3?\s+download\b",
    r"urllib\.request|requests\.(?:get|post)|httpx\.",
    r"\bssh\s",
    r"\bscp\s",
]
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n.*?\n\s*\2\b", re.DOTALL)


class IsolationGuardMiddleware(Middleware):
    def __init__(self, blocked_log: str | None = None, extra_path_patterns: list[str] | None = None) -> None:
        self._path_res = [re.compile(p, re.IGNORECASE) for p in PATH_PATTERNS + list(extra_path_patterns or [])]
        self._net_res = [re.compile(p, re.IGNORECASE) for p in NETWORK_PATTERNS]
        self._search_res = [re.compile(p, re.MULTILINE) for p in SEARCH_PATTERNS]
        self.blocked_log = Path(blocked_log) if blocked_log else None

    def check(self, tool_name: str, parameters: dict[str, Any]) -> str | None:
        """Return the reason a call is refused, or None when it may run."""
        blob = json.dumps(parameters, ensure_ascii=False, default=str)
        for rx in self._path_res:
            m = rx.search(blob)
            if m:
                return f"references benchmark files or held-out results ({m.group(0).strip()!r})"
        command = parameters.get("command")
        if isinstance(command, str):
            outside_heredocs = _HEREDOC.sub("<<HEREDOC>>", command)
            for rx in self._search_res:
                m = rx.search(outside_heredocs)
                if m:
                    return f"searches the whole filesystem ({m.group(0).strip()!r})"
            for rx in self._net_res:
                m = rx.search(outside_heredocs)
                if m:
                    return f"reaches the network ({m.group(0).strip()!r})"
        return None

    def wrap_tool_call(self, params: ToolCallParams, call_next: ToolCallFn) -> Any:
        reason = self.check(params.tool_name, params.parameters or {})
        if reason is None:
            return call_next(params)
        if self.blocked_log is not None:
            try:
                with open(self.blocked_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": params.tool_name,
                                        "reason": reason, "parameters": params.parameters},
                                       ensure_ascii=False, default=str) + "\n")
            except OSError:
                pass
        return {"error": f"Refused by the experiment's isolation policy: this call {reason}. Benchmark task files, "
                         f"tests, reference solutions, held-out results and the network are off limits. Work from "
                         f"the traces, the debugger analysis and the workspace."}
