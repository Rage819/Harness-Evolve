"""fid_census.analyze on another run (same definitions as fid_census.py; does not touch fid_census.json).

    $TAU/.venv/bin/python scripts/tau3/fid_census_run.py <run dir under tau3-runs> <out json>
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fid_census as F  # noqa: E402
L = F.L


def main(run, out):
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    tasks = {t["id"]: t for t in json.load(open(L.KB_DIR / "tasks.json"))}
    rows = []
    for d in sorted((Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs") / run).glob("task_*")):
        f = d / "agent/tau2_simulation.json"
        if not f.exists():
            continue
        s = json.load(open(f)); s = s["simulations"][0] if "simulations" in s else s
        if "infrastructure" in str(s.get("termination_reason") or ""):
            continue
        t = tasks[s["task_id"]]
        ok = ((s.get("reward_info") or {}).get("reward") or 0) >= 1
        basis = (t.get("evaluation_criteria") or {}).get("reward_basis")
        rec = {"traj": d.name, "task": s["task_id"], "ok": ok, "basis": basis, "term": s.get("termination_reason"),
               "gold_tools": sorted({F.tool_of(g["name"], g.get("arguments") or {})
                                     for g in t["evaluation_criteria"].get("actions") or []})}
        if basis == ["ACTION"]:
            rec["class"] = "action_basis" if not ok else "success"
            rows.append(rec); continue
        a = F.analyze(s, t, env_c); rec.update(a)
        rec["class"] = ("success" if ok else "a_fid" if a["fid"] else "c_maxsteps" if rec["term"] == "max_steps"
                        else "b_omission" if a["n_untouched_bad"] > 0 else "x_inconsistent")
        rows.append(rec)
    Path(out).write_text(json.dumps(rows, indent=1, default=str))
    print(len(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
