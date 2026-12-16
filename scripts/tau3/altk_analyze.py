#!/usr/bin/env python3
"""ALTK-Evolve on τ³ (docs/altk_tau3_prereg.md §2 M1 + noise): diagnostic 35 tasks, h0 vs P1 / P2 / P1Q.

h0 references: orion H200 (orion-consist-E1v2h0, 35x4) = primary, same hardware; A100 (E1v2-h0-diag, 35x4) as 2nd.
Noise measures per arm: share of tasks with mixed outcomes, mean within-task Bernoulli variance p(1-p),
pass^4 (all 4 trials pass) and pass@1 - pass^4 gap.
Writes experiments/altk-tau3/analysis_diag.json and prints a summary.
"""
import glob
import json
import random
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
X = HE / "experiments/altk-tau3"
OURS_Q = {"task_040", "task_053", "task_068", "task_070", "task_077", "task_088"}
EVO = set(json.load(open(HE / "experiments/ext_repos/evoskill-v2/examples/tau3_banking/split.json"))["dropped"]["task_ids"])
DEFECT = OURS_Q | EVO
DIAG = open(HE / "experiments/tau3-split/diagnostic_tasks.txt").read().split()


def from_jobs(d):
    out = {}
    for f in glob.glob(str(d / "jobs/*/task_*__*/result.json")):
        x = json.load(open(f))
        if x.get("exception_info"):
            out.setdefault(x["task_name"], []).append(None)
            continue
        rw = ((x.get("verifier_result") or {}).get("rewards") or {}).get("reward") or 0
        out.setdefault(x["task_name"], []).append(int(rw >= 1))
    return out


def from_labels(name):
    out = {}
    for r in json.load(open(HE / f"experiments/tau3-v2/labels_{name}.json")):
        out.setdefault(r["task"], []).append(int((r.get("reward") or 0) >= 1))
    return out


def stats(arm, tasks):
    ps, mixed, var, allp, n, exc = [], 0, 0.0, 0, 0, 0
    for t in tasks:
        v = arm.get(t, [])
        exc += sum(x is None for x in v)
        v = [x for x in v if x is not None]
        if not v:
            continue
        p = sum(v) / len(v)
        ps.append(p); n += len(v)
        mixed += 0 < p < 1
        var += p * (1 - p)
        allp += (len(v) >= 4 and all(v[:4]))
    k = len(ps)
    return {"tasks": k, "pass1": round(sum(ps) / k, 4), "mixed_tasks": mixed, "mixed_share": round(mixed / k, 3),
            "mean_var": round(var / k, 4), "pass4": allp, "pass4_rate": round(allp / k, 4), "trials": n, "exceptions": exc}


def paired(a, b, tasks, B=10000, seed=0):
    rnd = random.Random(seed)
    d = []
    for t in tasks:
        va = [x for x in a.get(t, []) if x is not None]; vb = [x for x in b.get(t, []) if x is not None]
        if va and vb:
            d.append(sum(va) / len(va) - sum(vb) / len(vb))
    m = sum(d) / len(d)
    bs = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(B))
    return {"diff": round(m, 4), "ci95": [round(bs[int(.025 * B)], 4), round(bs[int(.975 * B)], 4)], "n_tasks": len(d)}


def main():
    arms = {"h0_H200": from_labels("orion-consist-E1v2h0"), "h0_A100": from_labels("E1v2-h0-diag"),
            "P1": from_jobs(X / "P1-diag"), "P2": from_jobs(X / "P2-diag"), "P1Q": from_jobs(X / "P1Q-diag")}
    h0pool = {t: arms["h0_H200"].get(t, []) + arms["h0_A100"].get(t, []) for t in DIAG}
    valid = [t for t in DIAG if t not in DEFECT]
    res = {"defect_tasks_in_diag": sorted(set(DIAG) & DEFECT), "n_valid": len(valid)}
    for subset, T in (("all", DIAG), ("label_valid", valid)):
        res[subset] = {a: stats(v, T) for a, v in arms.items()}
        res[subset]["paired_vs_h0_H200"] = {a: paired(arms[a], arms["h0_H200"], T) for a in ("P1", "P2", "P1Q", "h0_A100")}
        res[subset]["paired_vs_h0_pool8"] = {a: paired(arms[a], h0pool, T) for a in ("P1", "P2", "P1Q")}
        res[subset]["paired_P2_vs_P1"] = paired(arms["P2"], arms["P1"], T)
        res[subset]["paired_P1Q_vs_P1"] = paired(arms["P1Q"], arms["P1"], T)
    # per task table
    res["per_task"] = {t: {a: arms[a].get(t, []) for a in arms} | {"defect": t in DEFECT} for t in DIAG}
    (X / "analysis_diag.json").write_text(json.dumps(res, indent=1))
    for subset in ("all", "label_valid"):
        print(f"== {subset}")
        for a in arms:
            print(f"  {a:8s}", res[subset][a])
        for k in ("paired_vs_h0_H200", "paired_vs_h0_pool8"):
            print(" ", k, res[subset][k])
        print("  P2-P1", res[subset]["paired_P2_vs_P1"], " P1Q-P1", res[subset]["paired_P1Q_vs_P1"])


if __name__ == "__main__":
    main()
