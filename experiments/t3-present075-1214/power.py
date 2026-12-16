"""Decidability of the primary rule (PREREG §6) at n_F = n_B = 27 (v2): P(useful), P(useless), P(undecided). $0."""
import numpy as np
rng = np.random.default_rng(1214)
def rule(f, b, B=1000):
    d = f.mean() - b.mean()
    bs = rng.choice(f, (B, f.size)).mean(1) - rng.choice(b, (B, b.size)).mean(1)
    lo, hi = np.quantile(bs, [0.05, 0.95])
    return 'useful' if d >= 0.30 and lo > 0 else ('useless' if hi < 0.10 else 'undecided')
for n in (27,):
    for pf, pb in [(0.125, 0.125), (0.4, 0.125), (0.5, 0.125), (0.6, 0.125), (0.8, 0.125), (0.7, 0.25), (0.5, 0.3), (0.6, 0.35), (0.7, 0.4), (0.9, 0.4)]:
        r = [rule(rng.random(n) < pf, rng.random(n) < pb) for _ in range(1000)]
        print(f'n={n} pF={pf} pB={pb}: useful {r.count("useful")/10:.0f}%  useless {r.count("useless")/10:.0f}%  undecided {r.count("undecided")/10:.0f}%')
