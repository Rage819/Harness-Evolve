"""DQ2-0 precheck ($0): replacement rate of the argument-replacement E+ on recorded E1v2-h0 trajectories.

For each run and each trigger point (low r: every open_bank_account_4821 call; high r: the first gated write), rebuild
the database just before the call by replaying the recorded calls, then run arg_replace.decide. Reports how often a
trigger finds a same-tool remaining gold action (replaced) and how often the arguments actually change (changed),
split by run outcome. Caveat: offline replay keeps the original continuation, so later triggers in a run see the
original (not the replaced) history.
    $TAU/.venv/bin/python scripts/tau3/arg_replace_precheck.py  -> experiments/tau3-DQ/arg_replace_precheck.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arg_replace as AR  # noqa: E402
import tau3_labels as L  # noqa: E402

HE = HERE.parents[1]
RUN = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
POINTS = {"low_r_open_bank": {"inner_tool": "open_bank_account_4821"}, "high_r_first_gated_write": {"first_gated_write": True}}


def main():
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    tasks = {t["id"]: t for t in json.load(open(L.KB_DIR / "tasks.json"))}
    ov = json.load(open(HE / "experiments/tau3-forkfix/E1v2-h0-orig_override.json"))
    recs = []
    for d in sorted(RUN.glob("task_*")):
        f = d / "agent/tau2_simulation.json"
        if not f.exists():
            continue
        s = json.load(open(f))
        s = s["simulations"][0] if "simulations" in s else s
        t = tasks[s["task_id"]]
        if (t.get("evaluation_criteria") or {}).get("reward_basis") == ["ACTION"]:
            continue
        reward = (s.get("reward_info") or {}).get("reward") or 0
        ok = bool(ov.get(d.name, reward >= 1)) if isinstance(ov.get(d.name), (bool, int, float)) else reward >= 1
        for pname, cfg in POINTS.items():
            env = L._env(t, env_c)
            n_writes = 0
            for m in s["messages"]:
                if m.get("role") not in ("assistant", "user"):
                    continue
                for tc in m.get("tool_calls") or []:
                    name, args, req = tc["name"], tc.get("arguments") or {}, tc.get("requestor", m["role"])
                    if name == "KB_search":
                        continue
                    if req == "assistant" and AR.triggers(cfg, name, args, n_writes):
                        new, rec = AR.decide(name, args, L.dbdump(env), t, env_c)
                        rec.update(point=pname, traj=d.name, task=s["task_id"], ok=ok)
                        recs.append(rec)
                    if AR.R.is_write(name, args):
                        n_writes += 1
                    L._apply(env, name, args, req)
    out = {}
    for pname in POINTS:
        X = [r for r in recs if r["point"] == pname]
        runs = {r["traj"] for r in X}
        out[pname] = {"trigger_calls": len(X), "runs_with_trigger": len(runs), "run_share": round(len(runs) / 138, 3),
                      "replaced": sum(r["replaced"] for r in X), "changed": sum(r.get("changed", False) for r in X)}
        for ok in (False, True):
            Y = [r for r in X if r["ok"] == ok]
            out[pname]["failed_runs" if not ok else "success_runs"] = {
                "calls": len(Y), "replaced": sum(r["replaced"] for r in Y), "changed": sum(r.get("changed", False) for r in Y)}
        out[pname]["tasks"] = dict(Counter(r["task"] for r in X))
    (HE / "experiments/tau3-DQ/arg_replace_precheck.json").write_text(json.dumps({"summary": out, "records": recs},
                                                                                   indent=1, default=str))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
