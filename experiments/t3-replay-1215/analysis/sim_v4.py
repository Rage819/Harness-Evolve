"""Decidability / FP sim of the exact v4 rule (PREREG_v4 §6, revised after REVIEW_v4 #4). usage: python sim_v4.py <null|d15|d30> <reps> <seed>
Per-context good rates from v2b (run/v2b_j086_ctx_base.json: B, F old fix per context). Comparison arm (F or Rd) = F_c;
treatment R_c = min(1, F_c + d * (1 - F_c) / mean(1 - F)) (gain lands where the headroom is). Other 5%. Bootstrap 500."""
import json, random, sys, os, collections
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, X + '/analysis')
import analyze_v4 as W, analyze_v3 as V
sc, reps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); d = {'null': 0, 'd15': .15, 'd30': .30}[sc]
J = [json.loads(l) for l in open(X + '/run/jobs_v4.jsonl')]; CT = V.ctx_table(J)
base = json.load(open(X + '/run/v2b_j086_ctx_base.json')); hr = sum(1 - f for b, f in base.values()) / len(base)
rng = random.Random(seed); C = collections.Counter()
for r in range(reps):
    S = collections.defaultdict(list)
    for j in J:
        b, f = base[j['ctx_key']]; p = {'B': b, 'F': f, 'Rd': f, 'R': min(1, f + d * (1 - f) / hr)}[j['arm']]
        x = 'Other' if rng.random() < .05 else ('Correct' if rng.random() < p else 'Wrong')
        S[(j['family'], j['ctx_key'], j['arm'])].append(x)
    C[W.verdict(W.boot(S, CT, 'R', 'F', n=500, seed=r))] += 1
print(sc, reps, 'headroom', round(hr, 3), dict(C), flush=True)
