"""Decidability of MEM - RAND (task-mean pass rate, 90% bootstrap CI over tasks and runs) with 36 tasks, k per arm, baseline p0 =
each task's h0 pass rate (RAND assumed = h0). Effect: +d on the tasks whose top-2 retrieval contains an applicable entry (53%),
0 elsewhere (realistic) or +d everywhere (optimistic). P(decisive HELPS) = P(CI low > 0); FP = same with d = 0."""
import random, json
P0 = [0.0,.5,0,0,0,.5,0,0,0,0,.5,0,.62,.5,.38,.25,0,0,0,0,0,0,0,0,.62,.25,.5,0,0,0,0,0,0,.75,.25,0]
def boot(by, B=600, rng=None):
    ts = list(by); out = []
    for _ in range(B):
        s = []
        for t in (rng.choice(ts) for _ in ts):
            a = [rng.choice(by[t][0]) for _ in by[t][0]]; b = [rng.choice(by[t][1]) for _ in by[t][1]]; s.append(sum(a) / len(a) - sum(b) / len(b))
        out.append(sum(s) / len(s))
    out.sort(); return out[int(.05 * B)], out[int(.95 * B)]
def sim(d, k, share, R=200, seed=1):
    rng = random.Random(seed); win = 0
    for _ in range(R):
        by = {}
        for i, p in enumerate(P0):
            eff = d if rng.random() < share else 0
            by[i] = ([rng.random() < min(1, p + eff) for _ in range(k)], [rng.random() < p for _ in range(k)])
        lo, hi = boot(by, rng=rng); win += lo > 0
    return win / R
for k in (4, 6):
    print(k, {d: (sim(d, k, .53), sim(d, k, 1.0)) for d in (0, .10, .15, .20)})
