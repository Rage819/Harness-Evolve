"""[v8.3 FINAL3 2026-12-11: a workspace with v6_units.json (AHE-proposer units applied by units.py) is checked by
guard_units.check instead: baseline-permitted edits allowed, plugin file + rule table pinned / sha-checked; otherwise
unchanged.]
Guard of an SWE workspace (workspace_swe.build, bench_swe.run_row): the pinned plugin file (benches.BENCH["swe"]
mw_sha), exactly that one middleware in code_agent.yaml, and every other h0 file unchanged except the files the loop
edits (systemprompt.md, tool_descriptions/*.tool.yaml, code_agent.yaml middleware block, v6_plugin.json, v6_meta.json).
check(ws) -> [problems]."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

X = Path(__file__).resolve().parent
EDITABLE = {"systemprompt.md", "code_agent.yaml", "v6_plugin.json", "v6_meta.json", "middleware/v6_plugin_swe.py"}


def check(ws) -> list:
    import yaml
    import benches as B
    ws = Path(ws)
    if (ws / "v6_units.json").exists():   # [v8.3 FINAL3] AHE-proposer units: guard_units.py
        import guard_units
        return guard_units.check(ws, "swe")
    probs = []
    e = B.BENCH["swe"]
    mw = ws / e["plugin"]
    if not mw.exists() or hashlib.sha256(mw.read_bytes()).hexdigest() != e["mw_sha"]:
        probs.append("plugin file missing or not the pinned one")
    try:
        y = yaml.safe_load((ws / "code_agent.yaml").read_text())
        if [m.get("import") for m in y.get("middlewares") or []] != ["middleware.v6_plugin_swe:V6SWEPluginMiddleware"]:
            probs.append("middlewares != [the SWE plugin]")
    except Exception as ex:  # noqa: BLE001
        probs.append(f"code_agent.yaml: {ex}")
    ref = json.loads((X / "h0_swe/h0_hashes.json").read_text())["files"]
    for rel, h in ref.items():
        if rel in EDITABLE or rel.startswith("tool_descriptions/"):
            continue
        p = ws / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
            probs.append(f"h0 file changed: {rel}")
    return probs
