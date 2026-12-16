"""Decidability of the stratified rule (REVIEW_1 #3). Pre-treatment stratum = draft M1 == WRONG (A0: the sent message).
Within the stratum: outcome O; corrected draft -> O ~ p_ok, uncorrected -> O ~ p_bad. Arm correction rates cB, cF.
Rule (stratum F - B): useful: diff >= +0.30 and 90% CI low > 0; useless: CI high < +0.10; else undecided.
Also: ITT F - B over all runs with the PREREG v1 rule."""
import random
rng = random.Random(3)
def ci(a, b, nb=800):
    if not a or not b: return None
    ka, kb = len(a), len(b)
    bs = sorted(sum(rng.choice(a) for _ in range(ka)) / ka - sum(rng.choice(b) for _ in range(kb)) / kb for _ in range(nb))
    return sum(a) / ka - sum(b) / kb, bs[int(.05 * nb)], bs[int(.95 * nb) - 1]
def arm(k, q, c, p_ok=.95, p_bad=.05):
    strat, allr = [], []
    for _ in range(k):
        if rng.random() < q:
            o = rng.random() < (p_ok if rng.random() < c else p_bad); strat.append(o)
        else: o = rng.random() < p_ok
        allr.append(o)
    return strat, allr
def run(k, q, cB, cF, n=400):
    out = {'useful': 0, 'useless': 0, 'undec': 0}; itt = 0
    for _ in range(n):
        sb, ab = arm(k, q, cB); sf, af = arm(k, q, cF)
        r = ci(sf, sb)
        v = 'undec' if r is None else 'useful' if r[0] >= .30 and r[1] > 0 else 'useless' if r[2] < .10 else 'undec'
        out[v] += 1
        m, lo, hi = ci(af, ab); itt += m >= .20 and lo > 0
    return {k2: round(100 * v / n) for k2, v in out.items()}, round(100 * itt / n)
if __name__ == '__main__':
    for k in (24, 32):
        for q in (0.25, 0.35):
            for cB, cF in ((0.1, 0.1), (0.3, 0.3), (0.1, 0.8), (0.3, 0.8), (0.1, 0.5), (0.3, 0.6)):
                s, i = run(k, q, cB, cF)
                print(f'k={k} q={q} cB={cB} cF={cF}: stratified useful {s["useful"]:3d}% useless {s["useless"]:3d}%  | ITT useful {i}%')
