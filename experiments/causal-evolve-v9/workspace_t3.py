"""τ³ workspaces of the v7 loop (= experiments/causal-evolve-v6/workspace.py with the v7 τ³ plugin
middleware/v6_plugin_t3.py:V6T3PluginMiddleware, the rule field except_wtypes and guard_t3.py): h0 + the pinned plugin
middleware + the edits switched on for one task.

  prompt edits (and the placebo)  appended to systemprompt.md as one "Operating notes" section ({% raw %} wrapped),
                                  in edit-id order
  tool_desc edits                 appended to the description of that top-level tool (tool_descriptions/<t>.tool.yaml)
  check edits                     rules in v6_plugin.json (read by middleware/v6_plugin_t3.py at run time)
v6_plugin.json = {"spec": adapter spec, "rules": [...], "max_vetoes"}; v6_meta.json = {"on_edits", "version"} (record
only; the loop reads the assignment from its own files). The workspace dir name is "v" + sha256 of its tree [:12], so
identical edit sets share one workspace. Every workspace passes guard_t3.py.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

X = Path(__file__).resolve().parent
HE = X.parents[1]
H0_SRC = HE / "experiments/tau3-ladder/run/ws/v47de9a54f791"   # read only; = τ³ h0 (tree = causal-evolve-v33-t3/h0_hashes.json)
H0_HASHES = HE / "experiments/causal-evolve-v33-t3/h0_hashes.json"
MW_SRC = X / "middleware/v6_plugin_t3.py"
MW_FILE = "middleware/v6_plugin_t3.py"
MW_IMPORT = "middleware.v6_plugin_t3:V6T3PluginMiddleware"
MW_BLOCK = ("middlewares:\n- import: middleware.v6_plugin_t3:V6T3PluginMiddleware\n  params:\n"
            "    data_path: ./v6_plugin.json\n    log_dir: ${env.TAU3_GATE_LOG_DIR}\n")
NOTES_HEAD = "## Operating notes"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tree_hashes(d: Path) -> dict:
    return {str(p.relative_to(d)): sha(p) for p in sorted(Path(d).rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def check_h0() -> None:
    ref = json.loads(H0_HASHES.read_text())
    ref = ref.get("files", ref)
    assert tree_hashes(H0_SRC) == ref, f"{H0_SRC} differs from the pinned τ³ h0 tree ({H0_HASHES})"


def top_tools() -> list:
    return sorted(p.name[:-len(".tool.yaml")] for p in (H0_SRC / "tool_descriptions").glob("*.tool.yaml"))


def clean(text: str) -> str:
    return re.sub(r"\{%|%\}|\{\{|\}\}", "", str(text)).strip()


def render(edits: list, spec: dict, rule_stats: dict, max_vetoes: int = 3) -> dict:
    """relative path -> new text, for the files that differ from h0."""
    out = {}
    # [v8 review 12-11 #9] a situational placebo (vehicle situational_rule) is a plugin rule, not a prompt sentence
    prompt = [e for e in edits if e["kind"] == "prompt" or (e["kind"] == "placebo" and
                                                            e.get("vehicle") != "situational_rule")]
    if prompt:
        body = "\n".join(f"- {clean(e['text'])}" for e in sorted(prompt, key=lambda e: e["eid"]))
        out["systemprompt.md"] = ((H0_SRC / "systemprompt.md").read_text().rstrip("\n") + "\n\n{% raw %}\n"
                                  + NOTES_HEAD + "\n" + body + "\n{% endraw %}\n")
    import yaml
    for t in sorted({e["tool"] for e in edits if e["kind"] == "tool_desc"}):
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
        # success side (what passing runs did, type level, relations.success_side) + the edit's own sentence; the
        # violation line itself is instantiated by the plugin from this conversation's values
        rule = {"rid": e["eid"], "pred": p, "wtype": w, "stats": st,
                "extra": (succ[:240] + " " + clean(e.get("text") or "")[:200]).strip()}
        if e.get("except_wtypes"):   # [v7] a '*' rule that does not apply to these write types (e.g. the END step)
            rule["except_wtypes"] = sorted({str(x) for x in e["except_wtypes"]})
        rules.append(rule)
    out["v6_plugin.json"] = json.dumps({"spec": spec, "rules": rules, "max_vetoes": max_vetoes}, indent=1,
                                       sort_keys=True)
    y0 = (H0_SRC / "code_agent.yaml").read_text()
    assert "\ntracers:" in y0 and "middlewares:" not in y0
    out["code_agent.yaml"] = y0.replace("\ntracers:", "\n" + MW_BLOCK + "tracers:", 1)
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
    assert {k: v for k, v in b.items() if k != "middlewares"} == a
    assert [m["import"] for m in b["middlewares"]] == [MW_IMPORT]
    vid = "v" + hashlib.sha256(json.dumps(tree_hashes(tmp), sort_keys=True).encode()).hexdigest()[:12]
    dst = dst_root / vid
    if dst.exists():
        shutil.rmtree(tmp)
    else:
        tmp.rename(dst)
    import guard_t3 as guard
    probs = guard.check(dst)
    assert not probs, f"guard: {dst}: {probs}"
    return dst
