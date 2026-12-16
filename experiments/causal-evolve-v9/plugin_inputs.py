"""Evidence for the proposer, with separate group estimates within each class."""
from __future__ import annotations

from pathlib import Path

import semantic as SM
import causal_rel as CR  # [v8.3 FINAL4]

def channel_files(e: dict) -> list:
    ch = e.get("channel") or e.get("kind")
    if ch == "prompt":
        return ["systemprompt.md (operating notes)"]
    if ch == "tool_desc":
        return [f"tool_descriptions ({e.get('tool')})"]
    if ch in ("situ", "check"):
        return ["middleware plugin rule (v6_plugin.json)"]
    if ch == "unit":   # [v8.3 FINAL3] an AHE-proposer unit: the workspace files its hunks touch
        return list(e.get("files") or [])
    return [str(ch)]


def change_evaluation(c, i: int, recs_round: list, state: dict, stmts: dict) -> dict:
    """One report per removal group. Neither same-class nor co-active edits share credit."""
    from interventions import guidance
    lookup = {e["eid"]: e for e in state["edits"]}
    out = []
    for m in state["rounds"][str(i)]["contrasts"]:
        group = [lookup[x] for x in m["group"]]
        out.append({**m, "change_id": "+".join(m["group"]),
                    "description": " / ".join(e["text"] for e in group),
                    "files": sorted({f for e in group for f in channel_files(e)}),
                    "guidance": {e["eid"]: guidance(e) for e in group},
                    "rule_effects": {e["eid"]: e["effects"] for e in group}})
    return {"evaluating_iteration": i, "source": "paired removal: full minus control",
            "change_evaluations": out}


def causal_graph_md(c, i: int, reg: dict, stmts: dict, state: dict) -> str:
    """analysis/causal_graph.md: layers top-down; per class: definition, rule, status, member tasks -> detail files."""
    lay = SM.layered(reg, stmts) if reg.get("classes") else {}
    rels = state.get("relations") or {}
    det = {}
    for st in sorted(stmts.values(), key=lambda s: s.get("round") or 0):
        d = (st.get("diag") or {}).get("file")
        if d and st.get("task"):
            det[st["task"]] = d
    lines = [f"# Layered causal graph (index of this analysis; round {i})", "",
             "upper = the same mechanism in several tasks and several kinds of steps; mid = several tasks, one kind of "
             "step; specific = one task. Each class lists its member tasks with the debugger detail file to read.", ""]
    for layer in ("upper", "mid"):
        gs = sorted([g for g, v in lay.items() if v["layer"] == layer], key=lambda g: -len(lay[g]["scope"]["T"]))
        lines.append(f"## {layer} ({len(gs)} classes)")
        for g in gs:
            v, R = lay[g], rels.get(g) or {}
            q = (R.get("scope") or {}).get("q")
            lines += [f"### {g}: {v['name']}", f"- definition: {v['definition']}",
                      f"- write types: {', '.join(v['scope']['W'])}"]
            nd = CR.node(c, g, {**v, "members": (reg.get("classes") or {}).get(g.split("/")[0], {}).get("members") or []},
                         state, stmts)   # [v8.3 FINAL4] the class node's explicit causal relation + evidence + verdict
            rel, ev = nd["relation"], nd["evidence"]
            if rel:
                lines += [f"- situation: {rel['situation']}", f"- wrong action: {rel['wrong_action']}",
                          f"- consequence: {rel['consequence']}", f"- correct action: {rel['correct_action']}"]
            elif q:
                lines.append(f"- rule: {q}")
            lines.append(f"- evidence: {ev['n_fail_runs']} failing runs in {ev['n_fail_tasks']} tasks; runs that did the "
                         f"correct action: {ev['did_correct_passed']} passed of {ev['did_correct_total']}")
            for e in state.get("edits", []):
                if e["target"] != g:
                    continue
                m = e.get("last_pair", {})
                lines.append(f"- {e['eid']} {e['status']} {e['kind']} group={m.get('group')} "
                             f"n={m.get('n',0)} full-minus-removal={m.get('delta_pass')} "
                             f"debugger={e.get('effects', {})}")
            T = sorted(v["scope"]["T"])
            lines.append("- member tasks: " + ", ".join(
                f"{t} ({Path(det[t]).relative_to(Path(det[t]).parents[1]) if t in det else 'no detail'})" for t in T))
            lines.append("")
    n_spec = sum(1 for v in lay.values() if v["layer"] == "specific")
    lines.append(f"## specific: {n_spec} classes (single task; not listed)")
    return "\n".join(lines) + "\n"
