"""Decidability / FP sim of the exact v3 verdict rules (PREREG_v3 §6, revised). usage: python sim_v3.py <scenario> <reps> <seed>
Per-context P(good) with offset U(-.15,.15): B J061 .15 / J054 0 ; F J061 .30 / J054 0 (v2b) ; R = F + dR[fam] ; G first decision = R.
Samples are good/bad/other (Other 10%). Gate: each bad G sample is 'gated' w.p. .7, post-block good w.p. pg. Bootstrap n=500."""
import json, random, sys, os, collections
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, X + '/analysis')
import analyze_v3 as V
SC = {'null': ({'J061': 0, 'J054': 0}, .2), 'both30': ({'J061': .30, 'J054': .30}, .5), 'single': ({'J061': 0, 'J054': .6}, .5),
      'big': ({'J061': .6, 'J054': .6}, .8)}
sc, reps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); dR, pg = SC[sc]
J = [json.loads(l) for l in open(X + '/run/jobs_v3.jsonl')]; CT = V.ctx_table(J)
base = {'B': {'J061': .15, 'J054': 0}, 'F': {'J061': .30, 'J054': 0}}
rng = random.Random(seed); CR = collections.Counter(); CG = collections.Counter()
for r in range(reps):
    off = {}; S = collections.defaultdict(list)
    for j in J:
        f = j['family']; o = off.setdefault(j['ctx_key'], rng.uniform(-.15, .15))
        p = base[j['arm']][f] if j['arm'] in base else base['F'][f] + dR[f]
        if rng.random() < .10: x = 'Other'
        else: x = 'Correct' if rng.random() < min(1, max(0, p + o)) else 'Wrong'
        if j['arm'] == 'G' and x == 'Wrong' and rng.random() < .7:
            x = 'Correct' if rng.random() < pg else 'Wrong'; S[(f, j['ctx_key'], 'Gg')].append(x)
        S[(f, j['ctx_key'], j['arm'])].append(x)
    rr, fp, g, ng = V.primary(S, CT, n=500, seed=r)
    CR[V.verdict_R(rr, fp)] += 1; CG[V.verdict_G(g, ng).split(' (')[0]] += 1
print(sc, reps, 'R:', dict(CR), 'G:', dict(CG), flush=True)
