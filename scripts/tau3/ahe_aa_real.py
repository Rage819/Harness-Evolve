"""A/A measurement of AHE's real keep/rollback rule with the loop's real task lists (docs/ahe_aa_real_lists_prereg.md).
EVO pool (29 train tasks x 4 h0 runs). Each task: 2 baseline + 2 pseudo-edit runs, all C(4,2)=6 splits, tasks independent.
Real code rule (evolve_ahe.compute_iteration_diff / evaluate_changes, k=2, task pass = 2/2). Exact (no simulation error).
"""
import itertools, json, random, sys
from pathlib import Path
import numpy as np

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import astat_placebo as AP

MAN = HE / "experiments/he-tau3-e2e-loop/runs"
EDITS = {}
for it in ("iteration_001", "iteration_002"):
    for c in json.load(open(MAN / it / "evolve/change_manifest.json"))["changes"]:
        if c["id"] in ("chg-1", "chg-2", "chg-4"):
            EDITS[c["id"]] = (c["predicted_fixes"], c["risk_tasks"])


def per_task(y):
    """P(flipped), P(regressed) over the 6 splits of 4 runs into baseline 2 / after 2."""
    f = r = 0
    for b in itertools.combinations(range(4), 2):
        a = [i for i in range(4) if i not in b]
        bp = all(y[i] for i in b); ap = all(y[i] for i in a)
        f += (not bp) and ap; r += bp and (not ap)
    return f / 6, r / 6


def pbinom(ps):
    d = np.array([1.0])
    for p in ps:
        d = np.convolve(d, [1 - p, p])
    return d  # d[j] = P(exactly j events)


def verdicts(pred, risk, PF, PR):
    assert not set(pred) & set(risk)
    fx = pbinom([PF[t] for t in pred]); rk = pbinom([PR[t] for t in risk])
    r0 = rk[0]; f0 = fx[0]; fall = fx[-1] if pred else 0.0
    V = {"HARMFUL": (1 - r0) * f0, "MIXED": (1 - r0) * (1 - f0),
         "EFFECTIVE": r0 * fall if pred else 0.0,
         "PARTIALLY_EFFECTIVE": r0 * (1 - f0 - (fall if pred else 0.0)) if pred else 0.0,
         "INEFFECTIVE": r0 * f0}
    keep = V["MIXED"] + V["EFFECTIVE"] + V["PARTIALLY_EFFECTIVE"]
    return {"verdicts": {k: round(v, 4) for k, v in V.items()}, "keep": round(keep, 4), "rollback": round(1 - keep, 4),
            "P_any_regressed": round(1 - r0, 4), "P_any_fixed": round(1 - f0, 4), "P_fixed_and_regressed": round(V["MIXED"], 4)}


def main():
    P, _, _ = AP.pools()
    g = AP.by_task(P["EVO"])
    Y = {t: [r["ok"] for r in x] for t, x in g.items()}
    PF, PR = {}, {}
    for t, y in Y.items():
        PF[t], PR[t] = per_task(y)
    out = {"n_tasks": len(Y), "real": {}, "R_uni": {}}
    for cid, (pred, risk) in EDITS.items():
        res = verdicts(pred, risk, PF, PR)
        res["pred_flip_prob"] = {t: round(PF[t], 3) for t in pred}
        res["pred_h0_passes_of_4"] = {t: int(sum(Y[t])) for t in pred}
        res["risk_regress_prob"] = {t: round(PR[t], 3) for t in risk}
        res["risk_h0_passes_of_4"] = {t: int(sum(Y[t])) for t in risk}
        out["real"][cid] = res
        rng = random.Random(20261121); T = sorted(Y); ks = []; mx = []; ar = []
        for _ in range(2000):
            s = rng.sample(T, len(pred) + len(risk))
            v = verdicts(s[:len(pred)], s[len(pred):], PF, PR)
            ks.append(v["keep"]); mx.append(v["P_fixed_and_regressed"]); ar.append(v["P_any_regressed"])
        out["R_uni"][cid] = {"sizes": [len(pred), len(risk)], "keep_mean": round(float(np.mean(ks)), 4),
                             "keep_p2.5_p97.5": [round(float(np.percentile(ks, q)), 4) for q in (2.5, 97.5)],
                             "real_keep_percentile": round(float(np.mean(np.array(ks) <= res["keep"])), 4),
                             "P_fixed_and_regressed_mean": round(float(np.mean(mx)), 4),
                             "P_any_regressed_mean": round(float(np.mean(ar)), 4)}
    out["h0_passes_of_4_distribution"] = {k: sum(1 for y in Y.values() if sum(y) == k) for k in range(5)}
    json.dump(out, open(HE / "experiments/tau3-DQ/ahe_aa_real.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
