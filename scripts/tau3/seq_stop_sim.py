"""Zero-cost simulation of sequential elimination on the A2 bridge rollouts (plan fork request 2026-11-19).
Each branch state is one paired observation d = ok(arm) - ok(original); online-equivalent value
= 0.26 * mean_d(wrong-write states) + 0.74 * mean_d(right-write states). Rollouts arrive in random order; every
15 rollouts we look and stop the candidate if the upper bound est + z*SE < 0 (z = 2.54: one-sided 0.05, Bonferroni
over 9 looks). Null check: the same rule on sign-flipped d (true value 0).   python seq_stop_sim.py"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bridge_analyze as B  # noqa: E402

PW, Z, STEP = 0.2609, 2.54, 15


def est(d, w):
    a, b = d[w], d[~w]
    if len(a) < 5 or len(b) < 5:
        return None, None
    e = PW * a.mean() + (1 - PW) * b.mean()
    se = np.sqrt(PW ** 2 * a.var(ddof=1) / len(a) + (1 - PW) ** 2 * b.var(ddof=1) / len(b))
    return e, se


def run(d, w, rng, R=2000, flip=False):
    stops = []
    for _ in range(R):
        if flip:  # fresh sign flips each replicate: a candidate with true value 0 and the same noise
            d = np.abs(d) * rng.choice([-1, 1], len(d))
        o = rng.permutation(len(d))
        s = None
        for n in range(STEP, len(d) + 1, STEP):
            e, se = est(d[o[:n]], w[o[:n]])
            if e is not None and e + Z * max(se, 1e-9) < 0:
                s = n
                break
        stops.append(s)
    hit = [x for x in stops if x is not None]
    return {"stopped_share": round(len(hit) / R, 3),
            "stop_at_median": int(np.median(hit)) if hit else None,
            "stop_at_q25_q75": [int(np.percentile(hit, 25)), int(np.percentile(hit, 75))] if hit else None}


def main():
    rows = B.load(["A2bridge", "A2bridge-g0", "A2bridge-g1", "A2bridge-g2", "A2bridge-g3", "A2bridge-m1", "A2bridge-r2"])
    rng = np.random.default_rng(0)
    out = {}
    for a in ("D", "M26", "O6"):
        rr = [r for r in rows if r["arm"] == a]
        d = np.array([float(r["ok"]) - float(r["orig_ok"]) for r in rr])
        w = np.array([bool(r["a0_wrong"]) for r in rr])
        e, se = est(d, w)
        out[a] = {"n": len(d), "full_est_pp": round(100 * e, 1), "full_upper_pp": round(100 * (e + Z * se), 1),
                  "seq": run(d, w, rng),
                  "null_signflip": run(d, w, rng, R=1000, flip=True)}
    p = HERE.parents[1] / "experiments/tau3-diffpoint/seq_stop.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
