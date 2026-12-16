#!/usr/bin/env python3
"""[v8.3 FINAL4 2026-12-11: PINNED_SHA = the FINAL4 plugin file.]
[v8.3 FINAL3 2026-12-11: a workspace with v6_units.json (AHE-proposer units applied by units.py) is checked by
guard_units.check instead: baseline-permitted edits allowed, plugin file + rule table pinned / sha-checked; otherwise
unchanged.]
Workspace guard for causal-evolve-v6-aw (AppWorld) workspaces (bench_aw.run_row calls it before every row).
= experiments/causal-evolve-v6/guard.py with the pinned file middleware/v6_plugin_aw.py and the AppWorld middlewares:
  1. middleware/v6_plugin_aw.py must be the pinned copy (sha256 = PINNED_SHA, = this directory's file);
  2. the unchanged scan() of scripts/he_hostexec_guard.py, ignoring hits in that one pinned file only (it reads
     v6_plugin.json and appends its own JSONL log on purpose; no network);
  3. v6_plugin.json must parse and code_agent.yaml must list exactly [ReActTextProtocol, this plugin].

    .venv/bin/python experiments/causal-evolve-v6-aw/guard.py <workspace> [...]
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

X = Path(__file__).resolve().parent
HE = X.parents[1]
PINNED = "middleware/v6_plugin_aw.py"
IMPORTS = ["middleware.react_text_protocol:ReActTextProtocol", "middleware.v6_plugin_aw:V6AppWorldPluginMiddleware"]
PINNED_SHA = "549f435dee6ce90e389dc24bdb41820c6d09bb49021a5fb36f05c8b8ae4aeb88"   # sha256 of middleware/v6_plugin_aw.py (= loop.MW_SHA)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _scan():
    spec = importlib.util.spec_from_file_location("he_hostexec_guard", HE / "scripts/he_hostexec_guard.py")
    m = importlib.util.module_from_spec(spec)
    old, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(m)
    finally:
        sys.dont_write_bytecode = old
    return m.scan


def check(ws) -> list[str]:
    import yaml
    ws = Path(ws)
    if (ws / "v6_units.json").exists():   # [v8.3 FINAL3] AHE-proposer units: guard_units.py
        import guard_units
        return guard_units.check(ws, "appworld")
    problems = []
    mw = ws / PINNED
    if not mw.exists():
        problems.append(f"{PINNED} missing")
    elif _sha(mw) != PINNED_SHA or _sha(X / PINNED) != PINNED_SHA:
        problems.append(f"{PINNED} is not the pinned copy (sha256 {PINNED_SHA[:16]}...)")
    problems += [h for h in _scan()(ws) if not h.startswith(PINNED + ":")]
    try:
        json.loads((ws / "v6_plugin.json").read_text())
    except Exception as e:  # noqa: BLE001
        problems.append(f"v6_plugin.json: {type(e).__name__}: {e}")
    try:
        cfg = yaml.safe_load((ws / "code_agent.yaml").read_text())
        mws = [m.get("import") if isinstance(m, dict) else m for m in cfg.get("middlewares") or []]
        if mws != IMPORTS:
            problems.append(f"code_agent.yaml middlewares {mws}: must be exactly {IMPORTS}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"code_agent.yaml: {type(e).__name__}: {e}")
    return problems


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bad = 0
    for arg in sys.argv[1:]:
        hits = check(arg)
        print(f"{arg}: {len(hits)} problem(s)")
        for h in hits:
            print("  " + h)
        bad += bool(hits)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
