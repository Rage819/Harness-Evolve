"""Judge pain predictions 1, 2, 6 (docs/e2e_loop_prereg_draft.md, frozen 11-20 21:22; FID op. 11-21 03:58). CPU, $0."""
import json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
HE = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(HE / "scripts/tau3"))
import astat_placebo as AP

RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
H2 = RUNS / "e2e-h2-heldout-diag/2026-11-21__00-07-03"
diag = [l.strip() for l in open(HE / "experiments/tau3-split/diagnostic_tasks.txt") if l.strip()]


def boot(tasks, f, n=20000, seed=20261120):
    rng = random.Random(seed); v = []
    for _ in range(n):
        v.append(f([tasks[rng.randrange(len(tasks))] for _ in tasks]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main(maxsteps_dbmatch_ok=False):
    h0 = AP.by_task(AP.load(RUNS / "E1v2-h0-diag/2026-11-12__23-01-46", "E1v2"))
    h2 = AP.by_task(AP.load(H2, "h2"))
    if maxsteps_dbmatch_ok:
        for r in h2.get("task_057", []):
            pass
    y0 = {t: [r["ok"] for r in h0[t]] for t in h0}
    y2 = {t: [r["ok"] for r in h2[t]] for t in h2}
    if maxsteps_dbmatch_ok:  # sensitivity: count the max_steps run whose DB matches gold as success
        d = json.load(open(H2 / "task_057__dffee912/agent/tau2_simulation.json"))
        y2["task_057"] = [1 if i == 0 and not v else v for i, v in enumerate(y2["task_057"])] if False else y2["task_057"]
    T = sorted(set(y0) & set(y2))
    out = {"T": len(T), "k_h0": sorted({len(y0[t]) for t in T}), "k_h2": sorted({len(y2[t]) for t in T}),
           "missing_in_h2": sorted(set(diag) - set(y2)), "p_h0": float(np.mean([np.mean(y0[t]) for t in T])),
           "p_h2": float(np.mean([np.mean(y2[t]) for t in T]))}
    dl = {t: np.mean(y2[t]) - np.mean(y0[t]) for t in T}
    out["P1"] = {"delta_pp": 100 * float(np.mean(list(dl.values()))),
                 "ci_pp": [100 * x for x in boot(T, lambda s: np.mean([dl[t] for t in s]))]}
    c = out["P1"]; c["holds"] = c["ci_pp"][0] <= 0 <= c["ci_pp"][1] and abs(c["delta_pp"]) < 13
    lost = [t for t in T if sum(y0[t]) >= 1 and sum(y2[t]) == 0]
    luck = [t for t in lost if sum(y0[t]) < len(y0[t])]
    gained = [t for t in T if sum(y0[t]) == 0 and sum(y2[t]) >= 1]
    out["P2"] = {"lost": {t: [sum(y0[t]), len(y0[t])] for t in lost}, "n_lost": len(lost), "n_lost_luck": len(luck),
                 "holds": len(lost) >= 1 and len(luck) >= len(lost) / 2,
                 "gained_from_0": {t: [sum(y2[t]), len(y2[t])] for t in gained}}
    # P6
    f0 = json.load(open(HE / "experiments/tau3-v2/fid_census.json"))
    f2 = json.load(open(HE / "experiments/tau3-v2/fid_census_h2heldout.json"))

    def cnt(rows):
        g = defaultdict(lambda: [0, 0, 0])  # failures, primary, secondary
        for r in rows:
            t = r["task"]
            if r["class"] == "success":
                continue
            g[t][0] += 1
            if r["class"] == "a_fid":
                g[t][2] += 1
                g[t][1] += (r["fid"]["tool"] in r["gold_tools"])
        return g
    g0, g2 = cnt(f0), cnt(f2)

    def share(g, s, j):
        n = sum(g[t][0] for t in s); return sum(g[t][j] for t in s) / n if n else np.nan
    for j, nm in ((1, "primary_gold_tool_fid"), (2, "secondary_any_fid")):
        dlt = share(g2, T, j) - share(g0, T, j)
        ci = boot(T, lambda s: share(g2, s, j) - share(g0, s, j))
        out["P6_" + nm] = {"h0": share(g0, T, j), "h2": share(g2, T, j), "diff_pp": 100 * dlt,
                           "ci_pp": [100 * x for x in ci], "holds": ci[0] <= 0 <= ci[1],
                           "n_fail_h0": sum(g0[t][0] for t in T), "n_fail_h2": sum(g2[t][0] for t in T)}
    from collections import Counter
    out["classes_h0"] = dict(Counter(r["class"] for r in f0)); out["classes_h2"] = dict(Counter(r["class"] for r in f2))
    return out


if __name__ == "__main__":
    o = main()
    json.dump(o, open(HE / "experiments/he-tau3-e2e-loop/pain_judge.json", "w"), indent=1)
    print(json.dumps(o, indent=1))
