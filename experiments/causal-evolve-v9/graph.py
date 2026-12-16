"""Bottom layer (draft §2): one run graph per trial, built by code (no LLM), stored as is, success and failure alike.

build(adapter, trial_dir, round, ...) -> a JSON-able record:
  run_id, task, round, passed, on_edits (edits switched on in this run's workspace), fired (plugin vetoes),
  events     compact typed nodes in order: customer turns {type, turn} and calls {i, actor, name, wtype, op (read /
             write), obj, error, values, prov (write nodes only: value -> sources = provenance edges; [] = none)}
  slots      checks attached to write nodes / "missing write" nodes (adapter.attach), each with the structural
             predicates of its node (middleware/v6_plugin.py RunGraph.predicates: the same code the plugin runs) plus
             the slot predicates "missing" and "unwanted"
  unattached checks that could not be attached (kept, never forced)
The bottom layer records what happened and which check failed where; it never records "what caused the failure"
(causal claims are only made across runs, relations.py / interventions.py).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path


def slot_preds(g, slot: dict) -> dict:
    """Predicates of the node a slot is attached to. A missing write is evaluated as a pending write of that type at
    the end of the run (value predicates not applicable)."""
    if slot["missing"]:
        w = {"type": "call", "missing": True, "wtype": slot["wtype"], "obj": slot["obj"], "name": slot["wtype"],
             "values": [], "i": len(g.events), "op": "write"}
    else:
        w = g.events[slot["node"]]
    p = g.predicates(w)
    p["missing"] = bool(slot["missing"])
    p["unwanted"] = bool(slot["unwanted"])
    return p


def build(adapter, trial_dir, rnd: int | None = None) -> dict:
    run = adapter.load_run(trial_dir)
    g = run["graph"]
    slots, unatt = adapter.attach(run, g)
    for s in slots:
        s["preds"] = slot_preds(g, s)
        # [discover 12-10] typed provenance of each argument (raw material for discover.py; bottom layer = what happened)
        s["arg_src"] = {} if s["missing"] else g.arg_sources(g.events[s["node"]])
    ev = []
    for e in g.events:
        if e["type"] == "customer":
            ev.append({"type": "customer", "turn": e["turn"], "i": e["i"], "chars": len(e["text"])})
            continue
        x = {k: e[k] for k in ("i", "actor", "name", "wtype", "op", "obj", "error", "turn")}
        x["values"] = e["values"][:12]
        if e["op"] == "write":
            x["prov"] = {v: s for v, s in g.provenance(e).items()}
        ev.append(x)
    return {"run_id": run["run_id"], "task": run["task"], "round": rnd, "trial_dir": run["trial_dir"],
            "passed": run["passed"], "basis": run["basis"], "termination": run.get("termination"),
            "user_cost": run.get("user_cost"), "on_edits": list(run["meta"].get("on_edits") or []),
            "version": run["meta"].get("version"), "fired": run["meta"].get("fired") or [],
            "events": ev, "slots": slots, "unattached": unatt}


def save(records: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


def load(path: Path) -> list:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def coverage(records: list) -> dict:
    """Graph-builder / attachment coverage numbers (README "回放")."""
    n = len(records)
    graded = [r for r in records if r["passed"] is not None and r["basis"]]
    sl = [s for r in graded for s in r["slots"]]
    act = [s for s in sl if s["ctype"] == "action"]
    lit = [s for s in act if s.get("literal") is not None]
    writes = [e for r in graded for e in r["events"] if e.get("op") == "write"]
    wvals = [e for e in writes if e.get("values")]
    nprov = [e for e in wvals if all(e["prov"].get(v) for v in e["values"])]
    vals = [(v, s) for e in wvals for v, s in e["prov"].items()]
    un = [u for r in records for u in r["unattached"]]
    fail_runs = [r for r in graded if not r["passed"]]
    fail_with_failed_slot = [r for r in fail_runs if any(not s["passed"] for s in r["slots"])]
    pass_runs = [r for r in graded if r["passed"]]
    pass_all_action_ok = [r for r in pass_runs if all(s["passed"] for s in r["slots"] if s["ctype"] == "action")]
    return {
        "runs": n, "graded_runs": len(graded), "failed_runs": len(fail_runs),
        "write_nodes": len(writes), "write_nodes_with_values": len(wvals),
        "write_nodes_all_values_sourced": len(nprov),
        "values": len(vals), "values_with_provenance": sum(1 for _, s in vals if s),
        "slots": len(sl), "action_slots": len(act), "action_slots_matched": sum(s["passed"] for s in act),
        "action_slots_wrong_args": sum(s["detail"] == "wrong_args" for s in act),
        "action_slots_missing": sum(s["detail"] == "missing" for s in act),
        "unwanted_slots": sum(s["unwanted"] for s in sl),
        "semantic_vs_literal_disagree": sum(bool(s["passed"]) != bool(s["literal"]) for s in lit),
        "semantic_pass_literal_fail": sum(bool(s["passed"]) and not s["literal"] for s in lit),
        "unattached": {k: sum(u["kind"] == k for u in un) for k in sorted({u["kind"] for u in un})},
        "failed_runs_with_a_failed_slot": len(fail_with_failed_slot),
        "passed_runs_all_action_slots_ok": len(pass_all_action_ok), "passed_runs": len(pass_runs),
    }
