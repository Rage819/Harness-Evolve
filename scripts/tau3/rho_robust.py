"""rho robustness (docs/rho_robustness_prereg_2026-11-20.md, frozen 22:56, addendum 22:58). CPU, $0.

S_w (secondary, paired method): W_s = (y_orig - y_A0)^2 / 2, E = p_s(1-p_s); HT weights by stratum (F/S share of the
eligible source runs, states.json summary cand_w). T = pbar(1-pbar), pbar = weighted A0 mean. rho = (T-W)/T.
Main criterion (addendum): W_post / W_start, W_start = 0.079 (DQ21, 13 cluster tasks); upper CI < 1 -> lock-in holds;
lower >= 1 or rho CI contains 0 -> retract; else undecidable. S_ob (main, replicate method, dq22i_A0 k=2) runs after DQ2-2.
Two-level task-clustered bootstrap, 5,000 draws, 95%.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
HE = Path(__file__).resolve().parents[2]
W_START = 0.079


def ff(name):
    out = {}
    for l in open(HE / f"experiments/tau3-forkfix/{name}.jsonl"):
        r = json.loads(l); out.setdefault(r["task_id"].rsplit("__k", 1)[0], []).append(float(r["new"] >= 1))
    return out


def est(rows, wF, mode):
    """rows: list of (stratum 'F'/'S', y_orig, [y_A0...])."""
    m = {}
    for g in ("F", "S"):
        x = [r for r in rows if r[0] == g]
        if not x:
            return None
        if mode == "paired":
            m[g] = (np.mean([np.mean([(r[1] - y) ** 2 / 2 for y in r[2]]) for r in x]), np.mean([np.mean(r[2]) for r in x]))
        else:  # replicate: k/(k-1) * sample variance of A0 replicates
            m[g] = (np.mean([np.var(r[2], ddof=1) for r in x if len(r[2]) >= 2]), np.mean([np.mean(r[2]) for r in x]))
    W = wF * m["F"][0] + (1 - wF) * m["S"][0]
    p = wF * m["F"][1] + (1 - wF) * m["S"][1]
    T = p * (1 - p)
    return dict(W=W, pbar=p, T=T, rho=(T - W) / T if T > 0 else np.nan, ratio=W / W_START)


def boot(by_task, wF, mode, n=5000, seed=20261121):
    tasks = sorted(by_task); rng = random.Random(seed); B = defaultdict(list)
    for _ in range(n):
        rows = []
        for _ in tasks:
            it = by_task[tasks[rng.randrange(len(tasks))]]
            rows += [it[rng.randrange(len(it))] for _ in it]
        e = est(rows, wF, mode)
        if e:
            for k, v in e.items():
                B[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in B.items()}


def verdict(e, ci):
    if ci["ratio"][1] < 1 and ci["rho"][0] > 0:
        return "lock-in holds"
    if ci["ratio"][0] >= 1 or ci["rho"][0] <= 0 <= ci["rho"][1]:
        return "retract"
    return "undecidable"


def run_Sw():
    S = json.load(open(HE / "experiments/tau3-H4/b/states.json"))
    nF, nS = S["summary"]["cand_w"]; wF = nF / (nF + nS)
    A0 = ff("h4b-A0"); by = defaultdict(list)
    for s in S["states"]:
        if s["set"] in ("wF", "wS") and s["state"] in A0:
            by[s["task"]].append(("S" if s["ok"] else "F", float(s["ok"]), A0[s["state"]]))
    rows = [r for v in by.values() for r in v]
    e = est(rows, wF, "paired"); ci = boot(by, wF, "paired")
    return {"set": "S_w", "method": "paired (orig + 1 A0)", "n_states": len(rows), "n_tasks": len(by), "wF": wF,
            "est": e, "ci95": ci, "verdict_rule_addendum": verdict(e, ci)}


if __name__ == "__main__":
    out = {"S_w": run_Sw()}
    p = HE / "experiments/tau3-H4/rho_robust.json"
    old = json.load(open(p)) if p.exists() else {}
    old.update(out); json.dump(old, open(p, "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
