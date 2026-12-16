"""Does more budget fix outcome-only judgment? (docs/problem_layer_budget_prereg.md, part 1). CPU only.

Per replicate: p_t ~ Jeffreys posterior from the pool's counts; before/after arms k Bernoulli runs per task;
effects null / global+ q / target+ q_t on the proposer's predicted tasks / harm h.
Rules: R1 AHE real rule (task pass = all k pass; ahe_rule_sim.verdict), R2 strict > on trial pass counts,
R3 one-sided paired t-test on per-task pass-rate differences (alpha 0.05).
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import astat_placebo as AP  # noqa: E402
from ahe_rule_sim import verdict  # noqa: E402

KS = (2, 4, 8, 16, 32)
N_REP = 4000
TCRIT = {35: 1.691, 29: 1.701}
SEC_PER_RUN = 707 / 4          # E1v2: A100 TP2, CONC 4 -> wall seconds per rollout
USD_PER_RUN = 0.0054
EFFECTS = [("null", 0.0), ("global+", 0.1), ("global+", 0.2), ("target+", 0.5), ("harm", 0.1)]


def pools():
    e1 = AP.load(AP.RUNS / "E1v2-h0-diag/2026-11-12__23-01-46", "E1v2")
    it1 = sum((AP.load(p, "it1") for p in sorted((AP.LOOP / "iteration_001/input/benchmark").glob("*"))), [])
    s301 = [dict(task=r["task"], ok=int((r.get("reward") or 0) >= 1), batch="s301")
            for r in json.load(open(HE / "experiments/tau3-v2/labels_h0-evo-s301.json"))
            if "infrastructure" not in str(r.get("termination") or "")]
    out = {}
    for name, rs in (("E1v2", e1), ("EVO", it1 + s301)):
        g = AP.by_task(rs)
        if name == "EVO":
            g = {t: x for t, x in g.items() if len(x) >= 4}
        out[name] = {t: (sum(r["ok"] for r in x), len(x)) for t, x in g.items()}
    return out


def run(counts, k, eff, rng, nrng, partial_only=False):
    tasks = sorted(counts)
    s = np.array([counts[t][0] for t in tasks], float); n = np.array([counts[t][1] for t in tasks], float)
    T = len(tasks); tcrit = TCRIT[T]
    keep1 = keep2 = keep3 = 0
    for _ in range(N_REP):
        p = nrng.beta(s + .5, n - s + .5)
        b = nrng.binomial(k, p)
        bpass = [i for i in range(T) if b[i] == k]
        bfail = [i for i in range(T) if b[i] < k]
        pool = [i for i in bfail if b[i] > 0] if partial_only else bfail
        pred = rng.sample(pool, min(3, len(pool))); risk = rng.sample(bpass, min(4, len(bpass)))
        kind, q = eff
        p2 = p.copy()
        if kind == "global+":
            p2 = p + q * (1 - p)
        elif kind == "target+" and pred:
            p2[pred] = p[pred] + q * (1 - p[pred])
        elif kind == "harm":
            p2 = p * (1 - q)
        a = nrng.binomial(k, p2)
        flipped = {i for i in bfail if a[i] == k}; regressed = {i for i in bpass if a[i] < k}
        keep1 += verdict(pred, risk, flipped, regressed) not in ("HARMFUL", "INEFFECTIVE")
        keep2 += a.sum() > b.sum()
        d = (a - b) / k
        sd = d.std(ddof=1)
        keep3 += bool(sd > 0 and d.mean() / (sd / np.sqrt(T)) > tcrit)
    return [round(x / N_REP, 3) for x in (keep1, keep2, keep3)]


def main():
    P = pools()
    rng = random.Random(20261122); nrng = np.random.default_rng(20261122)
    out = {"meta": dict(n_rep=N_REP, ks=KS, se_max=round(float(np.sqrt(.25 / N_REP)), 3),
                        pools={k: dict(n_tasks=len(v), n_runs=sum(x[1] for x in v.values()),
                                       n_pass=sum(x[0] for x in v.values())) for k, v in P.items()})}
    for pname, counts in P.items():
        T = len(counts); res = {}
        for k in KS:
            row = {}
            for e in EFFECTS:
                r1, r2, r3 = run(counts, k, e, rng, nrng)
                row[f"{e[0]}{e[1] if e[0] != 'null' else ''}"] = dict(R1_ahe=r1, R2_strict=r2, R3_ttest=r3)
            r1, r2, r3 = run(counts, k, ("null", 0.0), rng, nrng, partial_only=True)
            row["null_partial_only"] = dict(R1_ahe=r1, R2_strict=r2, R3_ttest=r3)
            for R in ("R1_ahe", "R2_strict", "R3_ttest"):
                row[f"discrim_{R}"] = round(row["global+0.2"][R] - row["null"][R], 3)
            row["cost_per_candidate"] = dict(runs=T * k, gpu_wall_h=round(T * k * SEC_PER_RUN / 3600, 1),
                                             usd=round(T * k * USD_PER_RUN, 2), x_loop_round=round(T * k / 60, 1))
            res[f"k{k}"] = row
            print(pname, k, json.dumps({kk: v for kk, v in row.items() if not kk.startswith("cost")}), flush=True)
        out[pname] = res
    o = HE / "experiments/problem-layer/budget_remedy_sim.json"
    o.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(o, "w"), indent=1)


if __name__ == "__main__":
    main()
