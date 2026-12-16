"""Source experiment analysis (docs/tau3_source_prereg.md):  python source_analyze.py
Arms E (executor random, user frozen), U (user random, executor frozen), N (both frozen) from source1-<arm>;
B (both random) reused from recover1S (k=3 per luck trajectory, pooled by task)."""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HE = Path(__file__).resolve().parents[2]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
OUT = HE / "experiments/tau3-source"


def outcomes(pattern, task_of=lambda tid: tid):
    res, seen = defaultdict(list), set()
    for p in glob.glob(str(RUNS / pattern)):
        for s in json.load(open(p))["simulations"]:
            key = (s["task_id"], s.get("trial"))
            if key in seen:
                continue
            seen.add(key)
            res[task_of(s["task_id"])].append(float((s.get("reward_info") or {}).get("reward") or 0) >= 1.0)
    return res


def var_u(xs):
    k = len(xs)
    if k < 2:
        return None
    p = np.mean(xs)
    return k / (k - 1) * p * (1 - p)


def identical_share(pattern):
    """N arm: share of tasks whose k trajectories are message-for-message identical (timings stripped)."""
    import re
    T = re.compile(r"\[Timing: [^\]]*\]")
    by = defaultdict(list)
    for p in glob.glob(str(RUNS / pattern)):
        for s in json.load(open(p))["simulations"]:
            by[s["task_id"]].append(json.dumps([(m.get("role"), T.sub("", m.get("content") or ""),
                                                 [(t.get("name"), t.get("arguments")) for t in
                                                  (m.get("tool_calls") or [])]) for m in s["messages"]]))
    return float(np.mean([len(set(v)) == 1 for v in by.values()])) if by else None


def main():
    meta = {m["traj"]: m["task"] for m in json.load(open(HE / "experiments/tau3-recover/meta.json"))}
    arms = {a: outcomes(f"source1-{a}/*/tau2/results.json") for a in "EUN"}
    arms["B"] = outcomes("recover1S-V/*/tau2/results.json", lambda tid: meta[tid.rsplit("__", 2)[0]])
    tasks = sorted(set(arms["E"]) & set(arms["U"]) & set(arms["N"]) & set(arms["B"]))
    V = {a: {t: var_u(arms[a][t]) for t in tasks} for a in arms}
    rng = np.random.default_rng(0)

    def stat(ts):
        m = {a: np.mean([V[a][t] for t in ts if V[a][t] is not None]) for a in arms}
        e, u = m["E"] - m["N"], m["U"] - m["N"]
        return m, (e / (e + u) if (e + u) > 0 else np.nan)

    m, share = stat(tasks)
    boots = defaultdict(list)
    for _ in range(5000):
        ts = [tasks[i] for i in rng.integers(0, len(tasks), len(tasks))]
        mb, sb = stat(ts)
        boots["share"].append(sb)
        for a in arms:
            boots[a].append(mb[a])
    ci = lambda v: [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]  # noqa
    res = {
        "n_tasks": len(tasks), "n_rollouts": {a: sum(len(arms[a][t]) for t in tasks) for a in arms},
        "Var": {a: [round(float(m[a]), 3)] + ci(boots[a]) for a in arms},
        "S1_executor_share": [round(float(share), 3)] + ci(boots["share"]),
        "validity": {"Var_N": round(float(m["N"]), 3), "N_identical_share": identical_share("source1-N/*/tau2/results.json")},
        "S2_mean_success": {a: round(float(np.mean([np.mean(arms[a][t]) for t in tasks])), 3) for a in arms},
        "S3_additivity": {"Var_E+Var_U-2Var_N": round(float(m["E"] + m["U"] - 2 * m["N"]), 3),
                          "Var_B-Var_N": round(float(m["B"] - m["N"]), 3)},
        "mixed_tasks": {a: int(sum(0 < np.mean(arms[a][t]) < 1 for t in tasks)) for a in arms},
        "per_task": {t: {a: [int(x) for x in arms[a][t]] for a in arms} for t in tasks},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_task"}, indent=1))


if __name__ == "__main__":
    main()
