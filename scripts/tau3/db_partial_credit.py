"""Partial credit from the final DB state, the tau2 way (11-29; deterministic, $0; tau2-bench venv).
  python db_partial_credit.py <out.json> <results.json> [<results.json> ...]
Per simulation: predicted env = task initial state + full message history (strict=False, as for re-grading);
gold env = initial state + gold actions (task embedded in the results.json = what the run was scored against).
Both DBs (agent + user) are flattened to leaf paths. R = paths where gold differs from initial (required changes).
  achieved = |{p in R: pred[p] == gold[p]}|, extra = |{p not in R: pred[p] != gold[p]}| (changes gold did not make)
  match = pred == gold on every path (must equal tau2's db_match).
Record level (table/data/<id>, agent+user merged): req_records(_ok), extra_records, diff_records (0 <=> match)."""
import json
import sys
from pathlib import Path

MISSING = "<missing>"


def flat(x, pre=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(flat(v, f"{pre}/{k}"))
        return out or {pre: "{}"}
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(flat(v, f"{pre}[{i}]"))
        return out or {pre: "[]"}
    return {pre: json.dumps(x, sort_keys=True, default=str)}


def dbs(env):
    d = {"agent": env.tools.db.model_dump() if env.tools is not None and env.tools.db is not None else None,
         "user": env.user_tools.db.model_dump() if env.user_tools is not None and getattr(env.user_tools, "db", None) is not None else None}
    return flat(d)


def main(out, files):
    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import Task
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    rows, gcache = [], {}
    for f in files:
        d = json.load(open(f))
        tasks = {t["id"]: Task.model_validate(t) for t in d["tasks"]}
        for s in d["simulations"]:
            task = tasks[s["task_id"]]; ist = task.initial_state
            idata = ist.initialization_data if ist else None; iact = ist.initialization_actions if ist else None
            hist = list(ist.message_history or []) if ist and ist.message_history else []
            key = (f.split("/runs/")[0], task.id, json.dumps(d["tasks"][[t["id"] for t in d["tasks"]].index(task.id)]["evaluation_criteria"], sort_keys=True))
            if key not in gcache:
                e0 = env_c(retrieval_variant="bm25"); e0.set_state(initialization_data=idata, initialization_actions=iact, message_history=hist, strict=False)
                eg = env_c(retrieval_variant="bm25"); eg.set_state(initialization_data=idata, initialization_actions=iact, message_history=hist, strict=False)
                for a in task.evaluation_criteria.actions or []:
                    try:
                        eg.make_tool_call(tool_name=a.name, requestor=a.requestor, **a.arguments)
                    except Exception:  # noqa: BLE001  (tau2 logs and continues)
                        pass
                gcache[key] = (dbs(e0), dbs(eg))
            init, gold = gcache[key]
            row = {"file": f, "sim": s["id"], "task": task.id, "trial": s.get("trial"), "term": s.get("termination_reason"),
                   "reward": (s.get("reward_info") or {}).get("reward"),
                   "tau2_db_match": ((s.get("reward_info") or {}).get("db_check") or {}).get("db_match")}
            try:
                sim = SimulationRun.model_validate(s)
                ep = env_c(retrieval_variant="bm25")
                ep.set_state(initialization_data=idata, initialization_actions=iact, message_history=list(sim.messages), strict=False)
                pred = dbs(ep)
            except Exception as ex:  # noqa: BLE001
                row["error"] = f"{type(ex).__name__}: {ex}"[:300]; rows.append(row); continue
            paths = set(init) | set(gold) | set(pred)
            R = [p for p in paths if gold.get(p, MISSING) != init.get(p, MISSING)]
            rec = lambda q: "/".join(q.split("/")[2:5])  # table/data/<id>, agent and user copies merged
            Rr = {rec(q) for q in R}
            diff_r = {rec(q) for q in paths if pred.get(q, MISSING) != gold.get(q, MISSING)}
            row.update({"req_records": len(Rr), "req_records_ok": len(Rr - diff_r), "extra_records": len(diff_r - Rr),
                        "diff_records": len(diff_r)})
            row.update({"n_required": len(R), "achieved": sum(pred.get(p, MISSING) == gold.get(p, MISSING) for p in R),
                        "extra": sum(pred.get(p, MISSING) != gold.get(p, MISSING) for p in paths if p not in set(R)),
                        "match": all(pred.get(p, MISSING) == gold.get(p, MISSING) for p in paths)})
            rows.append(row)
        print(f"{len(rows)} rows after {f}", flush=True)
    Path(out).write_text(json.dumps(rows, indent=0))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
