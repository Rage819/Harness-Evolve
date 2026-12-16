"""Re-score branched (forked) tau2 runs with a corrected DB check.

Bug (found 2026-11-19 from the A0 control): for a task whose initial_state.message_history is non-empty, tau2's
EnvironmentEvaluator builds the GOLD db as  init + replay(message_history) + all gold actions.  Our branches put the
original trajectory prefix (with the agent's own writes) into message_history, so every prefix write is applied twice
on the gold side (once by the replay, once as a gold action) -> db mismatch whenever a prefix write is not idempotent.
The predicted side (init + replay(full trajectory incl. prefix)) is correct.

Fix: score with message_history removed from the task, i.e. gold = init + gold actions, predicted = init + replay(full
trajectory). This is exactly how an un-branched run of the same full conversation would be scored.

    $TAU/.venv/bin/python scripts/tau3/fork_rescore.py RUN_NAME BT_JSON [RUN_NAME BT_JSON ...]
Writes experiments/tau3-forkfix/<RUN_NAME>.jsonl: one line per (task_id, trial) with old and new reward."""
import glob
import json
import sys
from pathlib import Path

RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
OUT = Path(__file__).resolve().parents[2] / "experiments/tau3-forkfix"


def main(pairs):
    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import Task
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, bt in pairs:
        tasks = {t["id"]: t for t in json.load(open(bt))}
        rows, seen = [], set()
        for p in sorted(glob.glob(str(RUNS / name / "*/tau2/results.json"))):
            for s in json.load(open(p))["simulations"]:
                key = (s["task_id"], s.get("trial"))
                if key in seen or s["task_id"] not in tasks:
                    continue
                seen.add(key)
                t = dict(tasks[s["task_id"]])
                t["initial_state"] = dict(t.get("initial_state") or {})
                old = float((s.get("reward_info") or {}).get("reward") or 0)
                basis = set(t["evaluation_criteria"].get("reward_basis") or [])
                if basis == {"ACTION"}:  # action matching runs over the full trajectory: not affected by the bug
                    rows.append({"task_id": s["task_id"], "trial": s.get("trial"), "old": old, "check": old,
                                 "new": old, "basis": "ACTION"})
                    continue
                assert basis <= {"DB"}, (t["id"], basis)
                sim = SimulationRun.model_validate(s)
                res = {}
                for tag, hist in (("check", t["initial_state"].get("message_history")), ("new", None)):
                    tt = dict(t, initial_state=dict(t["initial_state"], message_history=hist))
                    try:
                        ri = EnvironmentEvaluator.calculate_reward(
                            environment_constructor=env_c, task=Task.model_validate(tt),
                            full_trajectory=sim.messages, env_kwargs={"retrieval_variant": "bm25"})
                        res[tag] = float(ri.reward)
                    except Exception as e:  # noqa: BLE001
                        res[tag] = None
                        res[tag + "_err"] = repr(e)[:300]
                rows.append({"task_id": s["task_id"], "trial": s.get("trial"), "old": old, **res})
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n = len(rows)
        agree = sum(1 for r in rows if r["check"] == r["old"])
        print(f"{name}: n={n} check==old {agree}/{n}  old={sum(r['old'] for r in rows)/max(n,1):.3f}  "
              f"new={sum((r['new'] or 0) for r in rows)/max(n,1):.3f}  errors={sum(1 for r in rows if r['new'] is None)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(list(zip(a[::2], a[1::2])))
