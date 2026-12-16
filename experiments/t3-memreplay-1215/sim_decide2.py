"""Fast decidability (REVIEW B2): same model as sim_decide.py but the decision CI = bootstrap over tasks of task-level differences
(as analyze.py after REVIEW), 1000 draws; R = 400 replications per cell. 36 tasks, P0 = h0 pass rates, k = 6 per arm.
Effect +d on a share of tasks (.53 = top-2 retrieval contains an applicable entry; 1.0 optimistic)."""
import random
P0 = [0.0,.5,0,0,0,.5,0,0,0,0,.5,0,.62,.5,.38,.25,0,0,0,0,0,0,0,0,.62,.25,.5,0,0,0,0,0,0,.75,.25,0]
def one(d, k, share, rng):
    diffs = []
    for p in P0:
        eff = d if rng.random() < share else 0
        a = sum(rng.random() < min(1, p + eff) for _ in range(k)) / k; b = sum(rng.random() < p for _ in range(k)) / k; diffs.append(a - b)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(1000))
    return bs[50] > 0, bs[949] < .05
for k in (6, 8):
    for share in (.53, 1.0):
        rng = random.Random(1215)
        row = []
        for d in (0, .10, .15, .20, .25):
            r = [one(d, k, share, rng) for _ in range(400)]
            row.append(f'd={d}: P(HELPS)={sum(x for x, _ in r) / 400:.2f} P(NOT)={sum(y for _, y in r) / 400:.2f}')
        print(f'k={k} share={share}: ' + '  '.join(row), flush=True)
