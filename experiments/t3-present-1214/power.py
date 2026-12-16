"""Decidability of the 090 rule. Outcome per run = first successful order on the gold account has all four fields right
(ITT; no order = wrong). Contrast arm - B, 90% percentile bootstrap CI over runs (2000).
useful: diff >= +0.20 and CI low > 0 ; useless: CI high < +0.10 ; else undecided."""
import random, sys
rng = random.Random(1)
def rule(a, b, nb=2000):
    k = len(a); m = sum(a) / k - sum(b) / k
    bs = sorted(sum(rng.choice(a) for _ in range(k)) / k - sum(rng.choice(b) for _ in range(k)) / k for _ in range(nb))
    lo, hi = bs[int(.05 * nb)], bs[int(.95 * nb) - 1]
    return 'useful' if m >= .20 and lo > 0 else 'useless' if hi < .10 else 'undec'
for pB in (0.5, 0.7):
    for k in (24, 32):
        row = []
        for d in (0.0, 0.15, 0.25, 0.35):
            pF = min(1, pB + d)
            r = [rule([rng.random() < pF for _ in range(k)], [rng.random() < pB for _ in range(k)], 600) for _ in range(400)]
            row.append(f"d={d:+.2f} useful {r.count('useful')/4:3.0f}% useless {r.count('useless')/4:3.0f}%")
        print(f'pB={pB} k={k}: ' + ' | '.join(row))
