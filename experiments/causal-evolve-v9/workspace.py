"""Workspaces of the v6 AppWorld loop: h0 + the pinned AppWorld plugin middleware + the edits switched on for one task.

h0 = h0/workspace (make_h0.py: agents/appworld_seed + AHE's fresh-init code_agent_patch, retry_attempts 8; tree
sha256 pinned in h0_hashes.json and identical to experiments/main-mh-aw's ahe_fresh_init record), so AHE, MH and v6
start from the same bytes.
  prompt edits (and the placebo)  appended AFTER `{{ native_instructions }}` in systemprompt.md as one "Operating
                                  notes" section ({% raw %} wrapped, edit-id order). The native instructions end with
                                  AppWorld's last instruction USER block, so the notes join that user message (the
                                  official prompt is never changed inside); role markers ("USER:" ...) and newlines are
                                  removed from edit texts so ReActTextProtocol never splits on them
  tool_desc edits                 appended to the description of execute_code (the only tool)
  check edits                     rules in v6_plugin.json (read by middleware/v6_plugin_aw.py at run time)
code_agent.yaml: the h0 file with the plugin appended to its middlewares, AFTER ReActTextProtocol
(middleware.v6_plugin_aw:V6AppWorldPluginMiddleware, data_path ./v6_plugin.json, log_dir ${env.TAU3_GATE_LOG_DIR} =
<trial>/agent set by scripts/tau3/nexau_worker.py; the plugin finds the API log at <trial>/appworld/tasks/<task>/logs).
v6_plugin.json = {"spec", "rules", "max_vetoes"}; v6_meta.json = {"on_edits", "version"} (record only). The workspace
dir name is "v" + sha256 of its tree [:12], so identical edit sets share one workspace. Every workspace passes guard.py.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

X = Path(__file__).resolve().parent
HE = X.parents[1]
H0_SRC = X / "h0/workspace"          # make_h0.py
H0_HASHES = X / "h0_hashes.json"
MW_SRC = X / "middleware/v6_plugin_aw.py"
MW_FILE = "middleware/v6_plugin_aw.py"
MW_IMPORT = "middleware.v6_plugin_aw:V6AppWorldPluginMiddleware"
BASE_MW = ["middleware.react_text_protocol:ReActTextProtocol"]
MW_ENTRY = {"import": MW_IMPORT, "params": {"data_path": "./v6_plugin.json", "log_dir": "${env.TAU3_GATE_LOG_DIR}"}}
NOTES_HEAD = "## Operating notes"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree_hashes(d: Path) -> dict:
    return {str(p.relative_to(d)): sha(p) for p in sorted(Path(d).rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def check_h0() -> None:
    ref = json.loads(H0_HASHES.read_text())
    ref = ref.get("files", ref)
    assert tree_hashes(H0_SRC) == ref, f"{H0_SRC} differs from the pinned AppWorld h0 tree ({H0_HASHES})"


def top_tools() -> list:
    return sorted(p.name[:-len(".tool.yaml")] for p in (H0_SRC / "tool_descriptions").glob("*.tool.yaml"))


def clean(text: str) -> str:
    """Edit text -> one safe line: no Jinja delimiters, no newlines, no ReAct role markers."""
    t = re.sub(r"\{%|%\}|\{\{|\}\}", "", str(text))
    t = re.sub(r"\s*\n\s*", " ", t)
    t = re.sub(r"(?i)\b(user|assistant|system)\s*:", r"\1 -", t)
    return t.strip()


def render(edits: list, spec: dict, rule_stats: dict, max_vetoes: int = 3) -> dict:
    """relative path -> new text, for the files that differ from h0."""
    import yaml
    out = {}
    # [v8 review 12-11 #9] a situational placebo (vehicle situational_rule) is a plugin rule, not a prompt sentence
    prompt = [e for e in edits if e["kind"] == "prompt" or (e["kind"] == "placebo" and
                                                            e.get("vehicle") != "situational_rule")]
    if prompt:
        body = "\n".join(f"- {clean(e['text'])}" for e in sorted(prompt, key=lambda e: e["eid"]))
        sp0 = (H0_SRC / "systemprompt.md").read_text()
        assert "{{ native_instructions }}" in sp0
        out["systemprompt.md"] = (sp0.rstrip("\n") + "\n\n{% raw %}\n" + NOTES_HEAD + "\n" + body + "\n{% endraw %}\n")
    for t in sorted({e["tool"] for e in edits if e["kind"] == "tool_desc"}):
        assert t in top_tools(), f"tool {t!r} not editable"
        p = f"tool_descriptions/{t}.tool.yaml"
        y = yaml.safe_load((H0_SRC / p).read_text())
        add = " ".join(clean(e["text"]) for e in sorted(edits, key=lambda e: e["eid"])
                       if e["kind"] == "tool_desc" and e["tool"] == t)
        y["description"] = str(y.get("description", "")).rstrip() + "\n\n" + add
        out[p] = yaml.safe_dump(y, sort_keys=False, allow_unicode=True)
    rules = []
    for e in sorted(edits, key=lambda e: e["eid"]):
        if e["kind"] == "situ" or (e["kind"] == "placebo" and e.get("vehicle") == "situational_rule"):
            # [v8] situational rule of a causal class / the situational placebo (situ.py)
            import situ
            rules.extend(dict(r, priority=e.get("priority", []), explore=e.get("explore", False))
                         for r in situ.plugin_rules(e, clean))
            continue
        if e["kind"] != "check":
            continue
        p, w, _c = e["target"].split("|")
        st = dict(rule_stats.get(e["target"]) or {})
        succ = clean(st.pop("success", "") or "") if not p.startswith("lacks:") else ""   # lacks: hint states it
        rule = {"rid": e["eid"], "pred": p, "wtype": w, "stats": st,
                "extra": (succ[:240] + " " + clean(e.get("text") or "")[:200]).strip()}
        if e.get("except_wtypes"):   # [aw 12-10] a '*' rule that does not apply to these write types
            rule["except_wtypes"] = sorted({str(x) for x in e["except_wtypes"]})
        rules.append(rule)
    out["v6_plugin.json"] = json.dumps({"spec": spec, "rules": rules, "max_vetoes": max_vetoes}, indent=1,
                                       sort_keys=True)
    y = yaml.safe_load((H0_SRC / "code_agent.yaml").read_text())
    assert [m["import"] if isinstance(m, dict) else m for m in y.get("middlewares") or []] == BASE_MW
    y["middlewares"] = list(y["middlewares"]) + [MW_ENTRY]
    out["code_agent.yaml"] = yaml.dump(y, default_flow_style=False, allow_unicode=True)   # = make_h0's dump style
    return out


def build(dst_root: Path, edits: list, spec: dict, rule_stats: dict, meta: dict, max_vetoes: int = 3) -> Path:
    """Build (or reuse) the workspace for this edit set; returns its path."""
    import yaml
    check_h0()
    files = render(edits, spec, rule_stats, max_vetoes)
    files["v6_meta.json"] = json.dumps(meta, indent=1, sort_keys=True)
    dst_root.mkdir(parents=True, exist_ok=True)
    tmp = dst_root / f".tmp-{hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]}"
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(H0_SRC, tmp, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    (tmp / "middleware").mkdir(exist_ok=True)
    shutil.copyfile(MW_SRC, tmp / MW_FILE)
    for rel, text in files.items():
        (tmp / rel).write_text(text)
    a, b = yaml.safe_load((H0_SRC / "code_agent.yaml").read_text()), yaml.safe_load((tmp / "code_agent.yaml").read_text())
    assert {k: v for k, v in b.items() if k != "middlewares"} == {k: v for k, v in a.items() if k != "middlewares"}
    assert [m["import"] for m in b["middlewares"]] == BASE_MW + [MW_IMPORT]
    vid = "v" + hashlib.sha256(json.dumps(tree_hashes(tmp), sort_keys=True).encode()).hexdigest()[:12]
    dst = dst_root / vid
    if dst.exists():
        shutil.rmtree(tmp)
    else:
        tmp.rename(dst)
    import guard
    probs = guard.check(dst)
    assert not probs, f"guard: {dst}: {probs}"
    return dst
