"""Single source of truth for τ³ right / wrong / omission labels (plan session standing rule, 11-19; $0).
Everything is derived from the tau2 judgement: the reward basis is DB (agent DB + user DB hashes) for every
banking_knowledge task we use (checked below); no separate matching rules.

  python tau3_labels.py label [--run E1v2-h0-diag/2026-11-12__23-01-46]   -> experiments/tau3-v2/labels_<run>.json
  python tau3_labels.py check                                              # label / reward consistency report

Labels come from the tau2 reward itself (DB-basis tasks): the final predicted DB (all recorded tool calls replayed on a
fresh bm25 env) is compared with the gold DB (initial state + gold actions), row by row over every table of the agent
and user DBs. Each differing row is attributed:
  a call that touched (created / changed) a differing row      -> WRONG
  a call that touched rows, none of them differing             -> RIGHT
  a call that touched nothing                                  -> NOOP   (KB_search -> READ)
  a gold action whose rows differ and that no call touched     -> OMISSION
  differing rows touched by neither                            -> unattributed (reported; must be explained)
ACTION-basis tasks (task_014/033/034): tau2's own action checks; unmatched gold actions are OMISSIONs.
Trajectory errors = WRONG calls + OMISSIONs (+ max_steps for runs cut before scoring).
Note: agent_discoverable_tools / user_discoverable_tools record which tools were unlocked / given / called, so an
extra unlock or an extra call of a read tool can itself be a differing row.
"""
import argparse
import os
import copy
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
HE = HERE.parents[1]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
DOMAIN = __import__("os").environ.get("TAU3_DOMAIN", "banking_knowledge")  # 2026-11-20: retail too (DB basis only)
KB_DIR = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains") / DOMAIN
OUT = HE / "experiments/tau3-v2"


def dbdump(env):
    out = {}
    for tag, db in (("agent", env.tools.db), ("user", getattr(env.user_tools, "db", None))):
        if db is None or (tag == "user" and db is env.tools.db):
            continue
        for tname, tbl in db.model_dump().items():
            if isinstance(tbl, dict) and "data" in tbl:          # banking_knowledge: {"data": {key: row}}
                rows = tbl["data"] or {}
            elif isinstance(tbl, dict):                          # retail etc. (2026-11-20): {key: row}
                rows = tbl
            else:
                continue
            for k, v in rows.items():
                out[(tag, tname, k)] = json.dumps(v, sort_keys=True, default=str)
    return out


def diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def _env(task, env_c):
    from tau2.data_model.tasks import Task
    ist = Task.model_validate(task).initial_state
    env = env_c(retrieval_variant="bm25") if DOMAIN == "banking_knowledge" else env_c()
    env.set_state(initialization_data=ist.initialization_data if ist else None,
                  initialization_actions=ist.initialization_actions if ist else None,
                  message_history=list(ist.message_history or []) if ist else [], strict=False)
    return env


def _apply(env, name, args, req):
    from tau2.data_model.message import ToolCall
    try:
        env.get_response(ToolCall(id="lbl", name=name, arguments=args, requestor=req))
    except Exception:  # noqa: BLE001
        pass


def label_traj(s, task, env_c):
    """DB-diff labels: final predicted DB vs gold DB (the tau2 reward), rows attributed to the calls that touched them."""
    gold = (task.get("evaluation_criteria") or {}).get("actions") or []
    genv = _env(task, env_c)
    g_touch = []
    for i, g in enumerate(gold):
        b = dbdump(genv)
        _apply(genv, g["name"], g.get("arguments") or {}, g.get("requestor", "assistant"))
        g_touch.append(diff(b, dbdump(genv)))
    G = dbdump(genv)
    env = _env(task, env_c)
    calls = []
    for i, m in enumerate(s["messages"]):
        if m.get("role") not in ("assistant", "user"):
            continue
        for tc in m.get("tool_calls") or []:
            req = tc.get("requestor", m["role"])
            name, args = tc["name"], tc.get("arguments") or {}
            if name == "KB_search":
                calls.append({"msg": i, "req": req, "name": name, "touch": []})
                continue
            b = dbdump(env)
            _apply(env, name, args, req)
            calls.append({"msg": i, "req": req, "name": name, "args": args, "touch": sorted(diff(b, dbdump(env)))})
    P = dbdump(env)
    bad = diff(P, G)                       # rows where the final DB differs from the gold DB
    produced = set().union(*[set(map(tuple, c["touch"])) for c in calls]) if calls else set()
    for c in calls:
        t = set(map(tuple, c["touch"]))
        c["label"] = "READ" if c["name"] == "KB_search" else (
            "NOOP" if not t else ("WRONG" if t & bad else "RIGHT"))
        c["touch"] = [list(x) for x in t]
    omissions = []
    for i, g in enumerate(gold):
        miss = [r for r in g_touch[i] if r in bad and r not in produced]
        if miss:
            omissions.append({"gold": i, "name": g["name"], "requestor": g.get("requestor", "assistant"),
                              "args": g.get("arguments"), "rows": [list(r) for r in miss]})
    unattributed = [list(r) for r in bad if r not in produced and not any(r in t for t in g_touch)]
    return calls, omissions, {"n_bad_rows": len(bad), "bad_tables": sorted({r[1] for r in bad}),
                              "unattributed_rows": unattributed}


def load_tasks():
    """gold source: the environment loads tasks/task_*.json (environment.py); TAU3_GOLD=tasksjson keeps the old tasks.json."""
    if os.environ.get("TAU3_GOLD", "pertask") == "tasksjson":
        return {t["id"]: t for t in json.load(open(KB_DIR / "tasks.json"))}
    return {json.load(open(f))["id"]: json.load(open(f)) for f in sorted((KB_DIR / "tasks").glob("task_*.json"))}


def label(a):
    from tau2.registry import registry
    env_c = registry.get_env_constructor(DOMAIN)
    tasks = load_tasks()
    rows = []
    only = set(filter(None, os.environ.get("TAU3_LABEL_ONLY", "").split(",")))
    for d in sorted((RUNS / a.run).glob("*__*")):
        f = d / "agent/tau2_simulation.json"
        if not f.exists():
            continue
        s = json.load(open(f))
        if only and s["task_id"] not in only:
            continue
        t = tasks[s["task_id"]]
        basis = (t.get("evaluation_criteria") or {}).get("reward_basis")
        ri = s.get("reward_info") or {}
        if basis == ["ACTION"]:
            # action-basis tasks: tau2's own action checks (compare_args) are the judgement
            ac = ri.get("action_checks") or []
            om = [{"gold": k, "name": x["action"]["name"], "requestor": x["action"].get("requestor", "assistant"),
                   "args": x["action"].get("arguments")} for k, x in enumerate(ac) if not x.get("action_match")]
            calls, extra = [], {"action_basis": True}
        else:
            calls, om, extra = label_traj(s, t, env_c)
        rows.append({"traj": d.name, "task": s["task_id"], "reward": ri.get("reward"), "basis": basis,
                     "termination": s.get("termination_reason"), "calls": calls, "omissions": om, **extra})
        print(d.name, ri.get("reward"), Counter(c["label"] for c in calls), len(om), extra.get("n_bad_rows"), flush=True)
    name = a.run.split("/")[0] + os.environ.get("TAU3_LABEL_SUFFIX", "")
    (OUT / f"labels_{name}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=str))


def check(a):
    name = a.run.split("/")[0]
    rows = json.load(open(OUT / f"labels_{name}.json"))
    out = {"n": len(rows), "basis": dict(Counter(json.dumps(r["basis"]) for r in rows))}
    bad1, bad2 = [], []
    for r in rows:
        ok = (r["reward"] or 0) >= 1.0
        nw = sum(c["label"] == "WRONG" for c in r["calls"])
        no = len(r["omissions"])
        cut = r["termination"] == "max_steps"
        clean = nw == 0 and no == 0 and not cut and not r.get("unattributed_rows")
        r["_summary"] = {"ok": ok, "wrong": nw, "omissions": no, "max_steps": cut,
                         "bad_rows": r.get("n_bad_rows"), "unattributed": len(r.get("unattributed_rows") or [])}
        if clean and not ok:
            bad1.append(r)
        if ok and not clean:
            bad2.append(r)
    out["clean_but_failed"] = [{"traj": r["traj"], **r["_summary"]} for r in bad1]
    out["success_but_errors"] = [{"traj": r["traj"], **r["_summary"],
                                  "wrong_calls": [(c["msg"], c["name"], (c.get("args") or {}).get("agent_tool_name"))
                                                  for c in r["calls"] if c["label"] == "WRONG"],
                                  "omissions": [(o["name"], (o.get("args") or {}).get("agent_tool_name") or
                                                 (o.get("args") or {}).get("discoverable_tool_name")) for o in r["omissions"]]}
                                 for r in bad2]
    out["n_clean_but_failed"], out["n_success_but_errors"] = len(bad1), len(bad2)
    out["max_steps_unscored_but_db_match"] = [r["traj"] for r in rows if r["termination"] == "max_steps"
                                              and r.get("n_bad_rows") == 0]
    out["failed_with_unattributed_rows"] = [(r["traj"], r.get("unattributed_rows")[:3]) for r in rows
                                            if r.get("unattributed_rows")]
    out["failed_with_error_label"] = sum(1 for r in rows if (r["reward"] or 0) < 1 and not
                                         (r["_summary"]["wrong"] == 0 and r["_summary"]["omissions"] == 0
                                          and not r["_summary"]["max_steps"]))
    out["n_failed"] = sum(1 for r in rows if (r["reward"] or 0) < 1)
    (OUT / f"labels_{name}_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "check"])
    ap.add_argument("--run", default="E1v2-h0-diag/2026-11-12__23-01-46")
    a = ap.parse_args()
    {"label": label, "check": check}[a.cmd](a)
