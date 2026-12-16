"""Replay every task's gold actions on a fresh env (as tau2's evaluator does) and record actions whose tool returns an
"Error:" string or raises (11-29; $0; tau2-bench venv). Tasks are taken from run results.json files (= what runs were
scored against), first copy per task id; differing copies of the same id are reported.
  python gold_replay_check.py <out.json> <results.json> [...]"""
import hashlib
import json
import sys
from pathlib import Path


def main(out, files):
    from tau2.data_model.tasks import Task
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    seen, rows = {}, {}
    for f in files:
        for t in json.load(open(f))["tasks"]:
            hsh = hashlib.sha256(json.dumps(t["evaluation_criteria"], sort_keys=True).encode()).hexdigest()[:12]
            seen.setdefault(t["id"], {}).setdefault(hsh, f)
            if t["id"] in rows:
                continue
            task = Task.model_validate(t); ist = task.initial_state
            e = env_c(retrieval_variant="bm25")
            e.set_state(initialization_data=ist.initialization_data if ist else None,
                        initialization_actions=ist.initialization_actions if ist else None,
                        message_history=list(ist.message_history or []) if ist else [], strict=False)
            acts = []
            for a in task.evaluation_criteria.actions or []:
                h0 = e.get_db_hash()
                try:
                    r = str(e.make_tool_call(tool_name=a.name, requestor=a.requestor, **a.arguments)); err = r[:200] if r.startswith("Error") else None
                except Exception as ex:  # noqa: BLE001
                    err = f"raise {type(ex).__name__}: {ex}"[:200]
                acts.append({"name": a.name, "inner": (a.arguments or {}).get("agent_tool_name"), "changed": e.get_db_hash() != h0, "error": err})
            rows[t["id"]] = {"n_actions": len(acts), "n_error": sum(x["error"] is not None for x in acts),
                             "errors": [x for x in acts if x["error"]], "crit_hash": hsh}
    for k, v in seen.items():
        rows[k]["n_criteria_versions"] = len(v)
    Path(out).write_text(json.dumps(rows, indent=1))
    for k in sorted(rows):
        r = rows[k]; print(k, r["n_actions"], r["n_error"], r["n_criteria_versions"], "|", "; ".join(f'{x["inner"] or x["name"]}: {x["error"][:90]}' for x in r["errors"][:2]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
