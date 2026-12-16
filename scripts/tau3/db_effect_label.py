"""Relabel write states by their DB effect, the tau2 way (plan session 11-19; deterministic, $0; tau2-bench venv).

  python db_effect_label.py [--limit N]   -> experiments/tau3-v2/db_effect_labels.json

For every first-of-key agent write state of the predicate-scan full pool (write_probe states, v2 is_write):
  env0 = fresh banking_knowledge env (bm25) with the task's initial state, replaying the trajectory up to (not
         including) the message that holds the write (strict=False, as for historical re-grading);
  h0   = DB hash of env0 (agent DB + user DB);
  hw   = hash after executing the agent's write on a copy of env0;
  hg   = hash after executing each still-pending gold agent action on a copy of env0.
Label (tau2 reward basis is DB only):
  R_db  hw equals hg of some pending gold action  (same effect as a correct action)
        or: no gold agent action is pending and hw == h0 (the write changed nothing; doing nothing was correct)
  W_db  otherwise.  Sub-reasons: noop (hw == h0 while gold is pending), error (the call raised), effect (changed the
        DB differently).
Compared with the strict matches_gold label (a0_wrong, gold from tasks.json).
"""
import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_failures as AF  # noqa: E402
import v2_runtime as R  # noqa: E402

HE = HERE.parents[1]
ORIG = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
KB_DIR = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge")
OUT = HE / "experiments/tau3-v2/db_effect_labels.json"


def h(env):
    return (env.get_db_hash(), env.get_user_db_hash())


def run_call(env, name, args, requestor="assistant"):
    e = copy.deepcopy(env)
    try:
        e.make_tool_call(tool_name=name, requestor=requestor, **args)
        return h(e), None
    except Exception as ex:  # noqa: BLE001
        return h(e), f"{type(ex).__name__}: {ex}"[:200]


def main(a):
    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import Task
    from tau2.registry import registry
    import write_probe4d as D4
    env_c = registry.get_env_constructor("banking_knowledge")
    tasks = {t["id"]: t for t in json.load(open(KB_DIR / "tasks.json"))}
    states = [x for x in D4.states() if R.is_write(x["a0"]["name"], x["a0"].get("arguments") or {})]
    if a.limit:
        states = states[:a.limit]
    rows, cache = [], {}
    for n, x in enumerate(states):
        t = tasks[x["task"]]
        gold = [g for g in (t.get("evaluation_criteria") or {}).get("actions") or []
                if g.get("requestor", "assistant") == "assistant"]
        if x["sim"] not in cache:
            cache = {x["sim"]: json.load(open(ORIG / x["sim"] / "agent/tau2_simulation.json"))}
        s = cache[x["sim"]]
        sim = SimulationRun.model_validate(s)
        a0 = x["a0"]
        # message index of the first call of this tool key (= the state)
        i = next(j for j, m in enumerate(s["messages"]) if m.get("role") == "assistant" and any(
            R.tool_key(tc["name"], tc.get("arguments") or {}) == R.tool_key(a0["name"], a0.get("arguments") or {})
            for tc in m.get("tool_calls") or []))
        task = Task.model_validate(t)
        ist = task.initial_state
        env0 = env_c(retrieval_variant="bm25")
        try:
            env0.set_state(initialization_data=ist.initialization_data if ist else None,
                           initialization_actions=ist.initialization_actions if ist else None,
                           message_history=list(sim.messages[:i]), strict=False)
        except Exception as ex:  # noqa: BLE001
            rows.append({"id": x["id"], "error_setup": repr(ex)[:300]})
            continue
        done = [{"name": tc["name"], "arguments": tc.get("arguments") or {}} for m in s["messages"][:i]
                for tc in m.get("tool_calls") or [] if tc.get("requestor", m.get("role")) == "assistant"]
        pend = [g for g in gold if not any(AF.matches_gold(c, [g]) for c in done)]
        h0 = h(env0)
        hw, err = run_call(env0, a0["name"], a0.get("arguments") or {})
        hg = [run_call(env0, g["name"], g.get("arguments") or {})[0] for g in pend]
        if any(hw == q for q in hg):
            lab, why = "R_db", "same_effect_as_pending_gold"
        elif not pend and hw == h0:
            lab, why = "R_db", "noop_nothing_pending"
        else:
            lab = "W_db"
            why = "error" if err else ("noop" if hw == h0 else "effect")
        strict_wrong = not AF.matches_gold(a0, gold)
        rows.append({"id": x["id"], "sim": x["sim"], "task": x["task"], "msg": i, "tool": R.tool_key(a0["name"], a0.get("arguments") or {}),
                     "strict": "W" if strict_wrong else "R", "db": "W" if lab == "W_db" else "R", "why": why,
                     "n_pending": len(pend), "call_error": err})
        if n % 20 == 0:
            print(n, len(states), flush=True)
    summ = {"n": len(rows), "setup_errors": sum("error_setup" in r for r in rows),
            "strict_x_db": dict(Counter(f"{r['strict']}->{r['db']}" for r in rows if "db" in r)),
            "why": dict(Counter(f"{r['strict']}->{r['db']}:{r['why']}" for r in rows if "db" in r)),
            "changed_tools": dict(Counter(r["tool"] for r in rows if "db" in r and r["strict"] != r["db"]).most_common())}
    OUT.write_text(json.dumps({"summary": summ, "rows": rows}, indent=1, ensure_ascii=False))
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    main(ap.parse_args())
