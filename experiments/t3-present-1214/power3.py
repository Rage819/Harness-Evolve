"""Stratified rule (power2.py model): k per arm for B and F, threshold T: useful diff >= T and 90% CI low > 0."""
import random, power2 as P
P.rng.seed(7)
def run(k, q, cB, cF, T, n=300):
    u = 0
    for _ in range(n):
        sb, _ = P.arm(k, q, cB); sf, _ = P.arm(k, q, cF)
        r = P.ci(sf, sb, 500)
        u += r is not None and r[0] >= T and r[1] > 0
    return round(100 * u / n)
for k in (32, 40):
    for T in (0.25, 0.30):
        cells = [(q, cB, cF) for q in (0.25, 0.35) for cB, cF in ((0.1, 0.1), (0.3, 0.3), (0.1, 0.8), (0.3, 0.8), (0.1, 0.5), (0.3, 0.6))]
        print(f'k={k} T={T}: ' + ' | '.join(f'q{q} {cB}/{cF}:{run(k, q, cB, cF, T)}%' for q, cB, cF in cells), flush=True)
