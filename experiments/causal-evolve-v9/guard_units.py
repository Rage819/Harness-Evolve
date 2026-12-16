"""[v8.3 FINAL3 2026-12-11, NEW] Guard of a workspace that carries AHE-proposer units (units.py; marker file
v6_units.json written by units.UnitWS.build). guard.py / guard_t3.py / guard_swe.py (*.final3) delegate here when the
marker exists; without it their original exact checks run unchanged.

Edit permissions = AHE's baseline proposer (any file of the workspace; main-ahe-* guard only the proposer's paths),
except what the plugin owns:
  1. the plugin middleware file is the pinned copy (benches.BENCH[bench] plugin / mw_sha);
  2. the rule table v6_plugin.json is byte-identical to the one the loop's builder rendered for this edit set
     (sha256 recorded by the builder in v6_units.json as rule_table_sha) and parses; v6_meta.json parses;
  3. code_agent.yaml parses and lists the plugin middleware exactly once with the builder's params (other middlewares
     may be added, removed or reordered, as in the baselines);
  4. AppWorld / τ³: the unchanged scan() of scripts/he_hostexec_guard.py (hits in the pinned plugin file ignored), as in
     guard.py / guard_t3.py; SWE: no scan (guard_swe.py has none);
  5. every file that differs from the bench's h0 tree is either a file the loop itself renders (systemprompt.md,
     tool_descriptions/*, code_agent.yaml, v6_plugin.json, v6_meta.json, v6_units.json, the plugin file) or listed in
     v6_units.json files_changed (the files the applied units touch); no unit file is plugin-owned.
check(ws, bench) -> [problems].
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

X = Path(__file__).resolve().parent
WS_MOD = {"appworld": "workspace", "tau3": "workspace_t3", "swe": "workspace_swe"}
OWNED = {"v6_plugin.json", "v6_meta.json", "v6_units.json"}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plugin_entry(bench: str) -> dict:
    """The plugin's code_agent.yaml entry as the bench's workspace builder writes it."""
    import yaml
    W = importlib.import_module(WS_MOD[bench])
    if hasattr(W, "MW_ENTRY"):
        return dict(W.MW_ENTRY)
    return dict(yaml.safe_load(W.MW_BLOCK)["middlewares"][0])


def owned(bench: str) -> set:
    import benches as B
    return OWNED | {B.BENCH[bench]["plugin"]}


def loop_rendered(rel: str, bench: str) -> bool:
    return rel in ({"systemprompt.md", "code_agent.yaml"} | owned(bench)) or rel.startswith("tool_descriptions/")


def h0_hashes(bench: str) -> dict:
    W = importlib.import_module(WS_MOD[bench])
    ref = json.loads(Path(W.H0_HASHES).read_text())
    return ref.get("files", ref)


def check(ws, bench: str) -> list:
    import yaml
    import benches as B
    ws = Path(ws)
    probs = []
    e = B.BENCH[bench]
    mw = ws / e["plugin"]
    if not mw.exists() or _sha(mw) != e["mw_sha"] or _sha(X / e["plugin"]) != e["mw_sha"]:
        probs.append(f"{e['plugin']} missing or not the pinned copy")
    try:
        u = json.loads((ws / "v6_units.json").read_text())
    except Exception as ex:  # noqa: BLE001
        return probs + [f"v6_units.json: {type(ex).__name__}: {ex}"]
    try:
        json.loads((ws / "v6_plugin.json").read_text())
        if _sha(ws / "v6_plugin.json") != u.get("rule_table_sha"):
            probs.append("v6_plugin.json is not the rule table the loop rendered (rule_table_sha)")
    except Exception as ex:  # noqa: BLE001
        probs.append(f"v6_plugin.json: {type(ex).__name__}: {ex}")
    try:
        json.loads((ws / "v6_meta.json").read_text())
    except Exception as ex:  # noqa: BLE001
        probs.append(f"v6_meta.json: {type(ex).__name__}: {ex}")
    want = plugin_entry(bench)
    try:
        cfg = yaml.safe_load((ws / "code_agent.yaml").read_text())
        mws = [m for m in cfg.get("middlewares") or [] if (m.get("import") if isinstance(m, dict) else m) == want["import"]]
        if len(mws) != 1:
            probs.append(f"code_agent.yaml lists the plugin {len(mws)} times (must be exactly once)")
        elif not isinstance(mws[0], dict) or (mws[0].get("params") or {}) != (want.get("params") or {}):
            probs.append("code_agent.yaml: the plugin entry's params differ from the builder's")
    except Exception as ex:  # noqa: BLE001
        probs.append(f"code_agent.yaml: {type(ex).__name__}: {ex}")
    if bench in ("appworld", "tau3"):
        g = importlib.import_module("guard" if bench == "appworld" else "guard_t3")
        probs += [h for h in g._scan()(ws) if not h.startswith(e["plugin"] + ":")]
    listed = set(u.get("files_changed") or [])
    bad_owned = sorted(listed & owned(bench))
    if bad_owned:
        probs.append(f"units touch plugin-owned files {bad_owned}")
    ref = h0_hashes(bench)
    cur = {str(p.relative_to(ws)): _sha(p) for p in sorted(ws.rglob("*"))
           if p.is_file() and "__pycache__" not in p.parts}
    for rel in sorted(set(ref) | set(cur)):
        if ref.get(rel) == cur.get(rel) or loop_rendered(rel, bench) or rel in listed:
            continue
        probs.append(f"file differs from h0 and is not listed by any applied unit: {rel}")
    return probs
