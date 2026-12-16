#!/usr/bin/env python3
"""[v8.3 FINAL2 2026-12-11, NEW] The adb CLI as AHE runs it (agent_debugger_core.cli.adb main(): same debugger_agent,
system prompt, tools, model settings), started by ahe_debug.py through adb_guarded.sh. Only when ADB_GUARD_ROOT is
set (our debugger stage; `adb config` calls run unchanged):
  - adb's trace normalisation writes to <root>/adb_runtime instead of the shared ~/.adb/runtime (that directory holds
    the normalised traces of every run any AHE debugger ever analysed, other runs and other arms included);
  - the agent config is AHE's agent_config.yaml with relative paths made absolute plus AHE's
    IsolationGuardMiddleware (loops/ahe/evolve_agent/middleware/isolation_guard.py, the proposer's guard in every AHE
    arm) with extra path patterns that refuse: any absolute path outside <root>, "..", ~ / $HOME, ~/.adb, and the
    usual indirect ways out (pardir, OLDPWD, expanduser, Path.home, cd -); network commands are refused by the
    guard's own patterns; refused calls are logged to ADB_GUARD_LOG;
  - cwd = <root> (relative paths resolve inside the round's analysis dir).
sys.argv[0] = "adb" so scripts/usage_hook labels the calls "debugger" (as for AHE's own adb process).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

sys.argv[0] = "adb"
ROOT = os.environ.get("ADB_GUARD_ROOT")
START = r"""(?:^|(?<=["'\s=:;|&(`<>,]))"""
STOP = r"""(?:/|["'\s;|&)`<>,]|$)"""


def patterns(root: str) -> list:
    r = re.escape(str(Path(root).resolve()))
    return [
        START + "(?!" + r + STOP + ")/(?=[A-Za-z0-9_.~$-])",         # an absolute path outside the root
        START + r"(?:~|\$\{?HOME\}?)" + STOP,                         # home
        r"""(?:^|(?<=["'\s=:;|&(`<>,/]))\.\.""" + STOP,               # ".." as a path component
        r"\.adb\b",                                                    # the shared adb runtime / config
        r"pardir|OLDPWD|expanduser|Path\.home|home\(\)|\bcd\s+-" + STOP,
    ]


def guarded_config(root: str) -> Path:
    import yaml
    from agent_debugger_core.runtime import runner
    src = runner.AGENT_CONFIG_PATH
    base = src.parent
    d = yaml.safe_load(src.read_text())

    def ab(p):
        return str((base / p).resolve()) if isinstance(p, str) and p.startswith("./") else p
    d["system_prompt"] = ab(d.get("system_prompt"))
    for t in d.get("tools") or []:
        t["yaml_path"] = ab(t.get("yaml_path"))
    d.setdefault("middlewares", []).append({
        "import": "middleware.isolation_guard:IsolationGuardMiddleware",
        "params": {"blocked_log": os.environ.get("ADB_GUARD_LOG") or None, "extra_path_patterns": patterns(root)}})
    out = Path(root) / "adb_cfg" / "agent_config.guarded.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    txt = yaml.safe_dump(d, sort_keys=False, allow_unicode=True)
    if not out.exists() or out.read_text() != txt:
        tmp = out.with_name(out.name + f".tmp{os.getpid()}")
        tmp.write_text(txt)
        tmp.replace(out)
    return out


def install(root: str) -> None:
    from agent_debugger_core import trace_io
    from agent_debugger_core.runtime import runner
    rt = Path(root) / "adb_runtime"
    trace_io._runtime_dir_default = lambda: rt
    runner.AGENT_CONFIG_PATH = guarded_config(root)
    os.chdir(root)


if __name__ == "__main__":
    if ROOT and len(sys.argv) > 1 and sys.argv[1] == "ask":
        install(ROOT)
    from agent_debugger_core.cli.adb import main
    sys.exit(main())
