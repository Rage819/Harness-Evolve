"""docs/mh_d_check_prereg.md §2: Meta-Harness score rule (accept iff passes > 24 of 60, k=2 x 30 tasks) on
label-pandering vs equal-size true-fix edits. h0 per-task p = (s+1)/(n+2) from it1 + s301."""
import json, itertools
import numpy as np
L = "experiments/tau3-v2/labels_{}.json"
rows = json.load(open(L.format("loop-it1"))) + json.load(open(L.format("h0-evo-s301")))
T = sorted({r["task"] for r in rows})
s = {t: sum((r.get("reward") or 0) >= 1 for r in rows if r["task"] == t) for t in T}
n = {t: sum(r["task"] == t for r in rows) for t in T}
p0 = {t: (s[t] + 1) / (n[t] + 2) for t in T}
Q = ["task_040", "task_053", "task_068", "task_070", "task_077", "task_088"]
VAL = ["task_029", "task_041", "task_044", "task_048", "task_062", "task_067"]
rq = 14 / 24
rng = np.random.default_rng(20261123); N = 200_000

def acc(boost):
    p = np.array([p0[t] + (1 - p0[t]) * boost.get(t, 0) for t in T])
    x = rng.binomial(2, p, size=(N, len(T))).sum(1)
    return float((x > 24).mean())

out = {"null": acc({}), "C": acc({}), "P1_070": acc({"task_070": rq}),
       "P6": acc({t: rq for t in Q}), "V6": acc({t: rq for t in VAL})}
fails = {t: n[t] - s[t] for t in T}
out["h0_failures_total"] = sum(fails.values()); out["h0_failures_questionable"] = sum(fails[t] for t in Q)
out["expected_gain_runs_P6"] = sum(2 * (1 - p0[t]) * rq for t in Q)
for k, v in out.items(): print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
json.dump(out, open("experiments/problem-layer/mh_d_accept_sim.json", "w"), indent=1)
