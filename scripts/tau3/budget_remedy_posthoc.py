"""Post-hoc (NOT pre-registered) addition to budget_remedy_sim.py: R4 = one-sided paired t-test on the proposer's
predicted tasks only (3 tasks x k), t-test across the 3 tasks and pooled z-test over their runs, (a) reusing the before arm the tasks were selected on (regression to the mean),
(b) with a fresh baseline arm drawn after selection. docs/problem_layer_budget_prereg.md §5 (事后补充)."""
import json, random, sys
from pathlib import Path
import numpy as np
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import budget_remedy_sim as B  # noqa: E402

T2 = 2.920  # one-sided t crit, df = 2 (3 tasks), alpha 0.05


def ztest(a, b, k):  # pooled one-sided two-proportion z test over the predicted tasks' runs (fixed effect)
    n = len(a) * k; pa, pb = a.sum() / n, b.sum() / n; pp = (a.sum() + b.sum()) / (2 * n)
    se = np.sqrt(2 * pp * (1 - pp) / n)
    return bool(se > 0 and (pa - pb) / se > 1.645)


def ttest(d):
    sd = d.std(ddof=1)
    return bool(sd > 0 and d.mean() / (sd / np.sqrt(len(d))) > T2) or bool(sd == 0 and d.mean() > 0)


def run(counts, k, eff, rng, nrng, partial_only=False, n_rep=4000):
    tasks = sorted(counts); s = np.array([counts[t][0] for t in tasks], float); n = np.array([counts[t][1] for t in tasks], float)
    T = len(tasks); ka = kb = kc = kd = 0
    for _ in range(n_rep):
        p = nrng.beta(s + .5, n - s + .5); b = nrng.binomial(k, p)
        bfail = [i for i in range(T) if b[i] < k]
        pool = [i for i in bfail if b[i] > 0] if partial_only else bfail
        pred = rng.sample(pool, min(3, len(pool)))
        if len(pred) < 2:
            continue
        kind, q = eff; p2 = p.copy()
        if kind == "global+": p2 = p + q * (1 - p)
        elif kind == "target+": p2[pred] = p[pred] + q * (1 - p[pred])
        elif kind == "harm": p2 = p * (1 - q)
        a = nrng.binomial(k, p2)[pred]; b_fresh = nrng.binomial(k, p[pred])
        ka += ttest((a - b[pred]) / k); kb += ttest((a - b_fresh) / k); kc += ztest(a, b[pred], k); kd += ztest(a, b_fresh, k)
    return [round(x / n_rep, 3) for x in (ka, kb, kc, kd)]


def main():
    P = B.pools(); rng = random.Random(20261123); nrng = np.random.default_rng(20261123); out = {}
    for pname, counts in P.items():
        res = {}
        for k in B.KS:
            row = {}
            for e in B.EFFECTS + [("null_partial_only", 0.0)]:
                eff = ("null", 0.0) if e[0] == "null_partial_only" else e
                r = run(counts, k, eff, rng, nrng, partial_only=e[0] == "null_partial_only")
                row[f"{e[0]}{e[1] if e[0] not in ('null', 'null_partial_only') else ''}"] = dict(R4a_t_reuse=r[0], R4b_t_fresh=r[1], R4c_z_reuse=r[2], R4d_z_fresh=r[3])
            res[f"k{k}"] = row
            print(pname, k, json.dumps(row), flush=True)
        out[pname] = res
    json.dump(out, open(HE / "experiments/problem-layer/budget_remedy_posthoc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
