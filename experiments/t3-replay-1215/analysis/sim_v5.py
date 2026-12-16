"""Decidability / FP sim of the exact revised v5 rule (PREREG_v5 §6). usage: python sim_v5.py <scenario> <reps> <seed>
B = BA per family (v2b/v3/v4-like): K020 .06, J086 .33, J061 .05, J054 0; Hand .9/.9/.6/.7; Auto = B + d per family;
context offset U(-.15,.15); Other 10% (K020: 'k020oth' -> 35%). Includes the family-inclusion step (sim run with the pre-R2 gate on B/BA/AutoS/AutoX; Other is arm-independent here, so identical);
the sensitivity downgrade is not simulated (Other arm-independent). Bootstrap 300."""
import json, random, sys, os, collections
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, X + '/analysis')
import analyze_v5 as Z, analyze_v3 as V
SC = {'null': {}, 'd10': dict.fromkeys(Z.FAMS, .10), 'd20': dict.fromkeys(Z.FAMS, .20), 'd40': dict.fromkeys(Z.FAMS, .40),
      'j054only': {'J054': .8}, 'k020oth': dict.fromkeys(Z.FAMS, .20)}
sc, reps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); D = SC[sc]
J = [json.loads(l) for l in open(X + '/run/jobs_v5.jsonl')]; CT = V.ctx_table(J)
B = {'K020': .06, 'J086': .33, 'J061': .05, 'J054': 0}; H = {'K020': .9, 'J086': .9, 'J061': .6, 'J054': .7}
rng = random.Random(seed); C = collections.Counter(); CI = collections.Counter()
for r in range(reps):
    off = {}; S = collections.defaultdict(list)
    for j in J:
        f = j['family']; o = off.setdefault(j['ctx_key'], rng.uniform(-.15, .15)); d = D.get(f, 0)
        p = {'B': B[f], 'BA': B[f], 'Hand': H[f], 'AutoS': B[f] + d, 'AutoX': B[f] + d}[j['arm']]
        po = .35 if (sc == 'k020oth' and f == 'K020') else .10
        x = 'Other' if rng.random() < po else ('Correct' if rng.random() < min(1, max(0, p + o)) else 'Wrong')
        S[(f, j['ctx_key'], j['arm'])].append(x)
    inc, _ = Z.included(S, CT, n=300, seed=r); CI[tuple(inc)] += 1
    if not inc: C['not interpretable'] += 1; continue
    P = Z.primary(S, CT, inc, n=300, seed=r); C[P['AutoX'][3]] += 1
print(sc, reps, dict(C), 'inclusion', dict(CI.most_common(3)), flush=True)
