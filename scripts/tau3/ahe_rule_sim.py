"""Zero-effect / known-effect simulation of AHE's real keep/rollback rule (docs/ahe_real_rule_sim_prereg.md).

Real rule (evolve_ahe.compute_iteration_diff + evaluate_changes, k=2): task "pass" = all rollouts pass.
flipped = non-pass -> pass, regressed = pass -> non-pass. verdict from predicted_fixes / risk_tasks;
approximation of the LLM step: rollback iff verdict in {HARMFUL, INEFFECTIVE}.
Compared with the "strict >" rule (after-arm trial pass rate > before-arm). CPU only.
"""
import json, random, sys
from collections import Counter
from pathlib import Path
import numpy as np

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import astat_placebo as AP


def verdict(pred, risk, flipped, regressed):
    fx = sum(t in flipped for t in pred); rk = sum(t in regressed for t in risk)
    if rk and not fx: return "HARMFUL"
    if rk and fx: return "MIXED"
    if pred and fx == len(pred): return "EFFECTIVE"
    if fx: return "PARTIALLY_EFFECTIVE"
    return "INEFFECTIVE"


def sim(g, n_pred, n_risk, eff=None, n=5000, seed=20261121, partial_only=False):
    rng = random.Random(seed)
    tasks = [t for t, x in g.items() if len(x) >= 4]
    keep = acc = 0; V = Counter()
    for _ in range(n):
        before, after = {}, {}
        for t in tasks:
            y = [r["ok"] for r in g[t]]; rng.shuffle(y)
            before[t], after[t] = y[:2], y[2:4]
        bpass = [t for t in tasks if sum(before[t]) == 2]
        bfail = [t for t in tasks if sum(before[t]) < 2]
        pool = [t for t in bfail if sum(before[t]) == 1] if partial_only else bfail
        pred = rng.sample(pool, min(n_pred, len(pool))); risk = rng.sample(bpass, min(n_risk, len(bpass)))
        if eff:
            kind, q = eff
            for t in tasks:
                a = after[t]
                if kind == "global+":
                    a = [1 if (v == 0 and rng.random() < q) else v for v in a]
                elif kind == "target+" and t in pred:
                    a = [1 if (v == 0 and rng.random() < q) else v for v in a]
                elif kind == "harm":
                    a = [0 if (v == 1 and rng.random() < q) else v for v in a]
                after[t] = a
        flipped = {t for t in tasks if sum(before[t]) < 2 and sum(after[t]) == 2}
        regressed = {t for t in tasks if sum(before[t]) == 2 and sum(after[t]) < 2}
        v = verdict(pred, risk, flipped, regressed); V[v] += 1
        keep += v not in ("HARMFUL", "INEFFECTIVE")
        acc += sum(map(sum, after.values())) > sum(map(sum, before.values()))
    return {"keep_real": round(keep / n, 3), "accept_strict": round(acc / n, 3),
            "se": round(float(np.sqrt(0.25 / n)), 3), "verdicts": {k: round(c / n, 3) for k, c in V.most_common()}}


def main():
    P, _, _ = AP.pools()
    out = {}
    for pname in ("E1v2", "EVO"):
        g = AP.by_task(P[pname]); res = {}
        for (npd, nrk) in ((3, 4), (2, 4), (7, 10)):
            key = f"pred{npd}_risk{nrk}"
            res[key] = {"null": sim(g, npd, nrk)}
            if (npd, nrk) == (3, 4):
                res[key]["null_partial_only"] = sim(g, npd, nrk, partial_only=True)
                for e in (("global+", 0.1), ("global+", 0.2), ("target+", 0.3), ("target+", 0.5), ("harm", 0.1)):
                    res[key][f"{e[0]}{e[1]}"] = sim(g, npd, nrk, eff=e)
        out[pname] = res
    json.dump(out, open(HE / "experiments/tau3-DQ/ahe_rule_sim.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
