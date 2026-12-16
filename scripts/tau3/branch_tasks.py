"""T1 (docs/tau3_T1_prereg.md): branch points = state just before the agent's first gated write in the E1v2 h0 runs.
Writes experiments/tau3-T1/branch_tasks.json (tau2 Task dicts with initial_state.message_history) and branch_meta.json.
Run with the tau2 venv:  $TAU/.venv/bin/python scripts/tau3/branch_tasks.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_failures as AF  # noqa: E402

JOB = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
OUT = HERE.parents[1] / "experiments/tau3-T1"
GATED = {"call_discoverable_agent_tool", "change_user_email", "give_discoverable_user_tool", "transfer_to_human_agents"}


def is_gated(c):
    return c.get("name") in GATED and not AF.is_read_call(c)


def main():
    from tau2.registry import registry
    tasks = {t.id: t for t in registry.get_tasks_loader("banking_knowledge")()}
    OUT.mkdir(parents=True, exist_ok=True)
    out, meta = [], []
    for d in sorted(JOB.glob("task_*")):
        p = d / "agent/tau2_simulation.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        ri = s.get("reward_info") or {}
        gold = [x["action"] for x in (ri.get("action_checks") or [])]
        cut = None
        for i, m in enumerate(s["messages"]):
            if m.get("role") == "assistant" and any(is_gated(c) for c in AF._calls(m)):
                cut, call = i, next(c for c in AF._calls(m) if is_gated(c))
                break
        if cut is None:
            continue
        bid = f"{s['task_id']}__b{s['trial']}"
        hist = [{k: v for k, v in m.items() if k not in ("turn_idx", "timestamp")} for m in s["messages"][:cut]]
        t = tasks[s["task_id"]].model_dump(mode="json")
        t["id"] = bid
        t["initial_state"] = dict(t.get("initial_state") or {}, message_history=hist)
        out.append(t)
        meta.append({"branch_id": bid, "task": s["task_id"], "trial": s["trial"], "cut": cut,
                     "h0_ok": (ri.get("reward") or 0) >= 1.0, "orig_first_gated": call,
                     "orig_first_gated_correct": AF.matches_gold(call, gold), "gold": gold,
                     "last_role": hist[-1]["role"] if hist else None})
    # validate through tau2's own model
    from tau2.data_model.tasks import Task
    for t in out:
        Task.model_validate(t)
    (OUT / "branch_tasks.json").write_text(json.dumps(out, ensure_ascii=False))
    (OUT / "branch_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    from collections import Counter
    print(len(out), "branches;", Counter(m["last_role"] for m in meta),
          "orig correct", sum(m["orig_first_gated_correct"] for m in meta))


if __name__ == "__main__":
    main()
