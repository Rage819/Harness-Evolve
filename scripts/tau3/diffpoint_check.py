"""Zero-cost check for 'branch from the first difference point' (plan fork request 2026-11-19):
how many runs reach the first agent write, where it sits, and the cost a gate-type candidate's global eval would
save by branching there instead of starting from the task start.  python diffpoint_check.py"""
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import write_probe as W  # noqa: E402

RES = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46/tau2/results.json")
OUT = HERE.parents[1] / "experiments/tau3-diffpoint"


def ts(x):
    return dt.datetime.fromisoformat(x) if x else None


def main():
    sims = json.load(open(RES))["simulations"]
    rows = []
    for s in sims:
        M = s["messages"]
        first = next((i for i, m in enumerate(M) if m.get("role") == "assistant"
                      and any(W.is_agent_write(c) for c in (m.get("tool_calls") or []))), None)
        # cost proxies: user-sim API $ (user message cost), executor prefill ~ sum over assistant turns of context
        # chars, wall-clock time
        ctx, ex, ex_pre, u, u_pre = 0, 0, 0, 0.0, 0.0
        for i, m in enumerate(M):
            c = m.get("content") or ""
            c = c if isinstance(c, str) else json.dumps(c)
            if m.get("role") == "assistant":
                ex += ctx + len(c) + len(json.dumps(m.get("tool_calls") or []))
                if first is None or i < first:
                    ex_pre += ctx + len(c) + len(json.dumps(m.get("tool_calls") or []))
            if m.get("role") == "user":
                u += m.get("cost") or 0
                if first is None or i < first:
                    u_pre += m.get("cost") or 0
            ctx += len(c) + len(json.dumps(m.get("tool_calls") or []))
        t0, t1 = ts(s.get("start_time")), ts(s.get("end_time"))
        tw = ts(M[first].get("timestamp")) if first is not None else None
        time_pre = ((tw - t0).total_seconds() / max((t1 - t0).total_seconds(), 1)) if (tw and t0 and t1) else None
        rows.append({"task": s["task_id"], "ok": float((s.get("reward_info") or {}).get("reward") or 0) >= 1.0,
                     "reach": first is not None, "pos_msg": first / len(M) if first is not None else None,
                     "pos_user_turns": sum(m.get("role") == "user" for m in M[:first]) if first is not None else None,
                     "pre_exec": ex_pre / ex if (first is not None and ex) else None,
                     "pre_user": u_pre / u if (first is not None and u) else None, "pre_time": time_pre,
                     "user_cost": u})
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    R = [r for r in rows if r["reach"]]
    m = lambda k, rr=R: round(float(np.mean([r[k] for r in rr if r[k] is not None])), 3)  # noqa: E731
    reach = np.mean([r["reach"] for r in rows])
    # cost of a gate candidate's paired global eval relative to from-start (candidate arm only; the control arm is the
    # original h0 continuation either way): runs that never write cost 0, the rest cost their suffix share
    rel = {k: round(float(reach * (1 - m("pre_" + k))), 3) for k in ("exec", "user", "time")}
    res = {"n_sims": len(rows), "n_tasks": len(by),
           "reach_first_write_sims": round(float(reach), 3),
           "tasks_all_runs_write": sum(all(r["reach"] for r in v) for v in by.values()),
           "tasks_no_run_writes": sum(not any(r["reach"] for r in v) for v in by.values()),
           "reach_given_success": round(float(np.mean([r["reach"] for r in rows if r["ok"]])), 3),
           "reach_given_fail": round(float(np.mean([r["reach"] for r in rows if not r["ok"]])), 3),
           "first_write_pos_msg_share": m("pos_msg"), "first_write_user_turns_before": m("pos_user_turns"),
           "prefix_share": {"executor_prefill_proxy": m("pre_exec"), "user_sim_api": m("pre_user"),
                            "wall_time": m("pre_time")},
           "candidate_arm_cost_vs_from_start": rel,
           "pos_msg_quartiles": [round(float(q), 2) for q in np.percentile([r["pos_msg"] for r in R], [25, 50, 75])]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diffpoint.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
