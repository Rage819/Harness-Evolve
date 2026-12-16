"""REVIEW_v2 #5: synthetic false-positive / power check of the exact v2 verdict rule (two-stage bootstrap, n=500 draws per CI).
usage: python sim_fp.py <scenario null|mid|big> <reps> <seed>. Per-context random offset U(-.15,.15); prints verdict counts."""
import json, random, sys, os, collections
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, X + '/analysis')
import analyze_v2 as A
sc, reps, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
P = {'null': dict(KD=.6, KF=.6, JD=.5, JF=.5), 'mid': dict(KD=.7, KF=.7, JD=.35, JF=.65), 'big': dict(KD=.8, KF=.8, JD=.2, JF=.8)}[sc]
J = [json.loads(l) for l in open(X + '/run/jobs_v2b.jsonl')]
CT = collections.defaultdict(lambda: collections.defaultdict(list))
for j in J:
    if j['ctx_key'] not in CT[j['family']][j['trial']]: CT[j['family']][j['trial']].append(j['ctx_key'])
rng = random.Random(seed); V = collections.Counter()
for r in range(reps):
    off = {}; S = collections.defaultdict(list)
    for j in J:
        m = j['family'][0]; o = off.setdefault(j['ctx_key'], rng.uniform(-.15, .15))
        p = {'none': .1, 'B': .1, 'D': P[m + 'D'], 'F': P[m + 'F']}[j['arm']]
        S[(j['family'], j['ctx_key'], j['arm'])].append('Correct' if rng.random() < min(1, max(0, p + o)) else 'Wrong')
    def delta(s, SS):
        a, b = A.mech_eff(SS, s, 'J', 'F', 'D'), A.mech_eff(SS, s, 'K', 'F', 'D')
        return None if a is None or b is None else a - b
    allsub = {f: CT[f] for f in A.FAMS}
    d = A.boot(S, allsub, delta, n=500, seed=r); fbj = A.boot(S, {f: CT[f] for f in A.MECH['J']}, lambda s, SS: A.mech_eff(SS, s, 'J', 'F', 'B'), n=500, seed=r)
    d90 = A.boot(S, {g: CT[g] for g in A.FAMS if g != 'K090'}, delta, n=500, seed=r)
    v = ('SUPPORTED' if d[0] >= .20 and d[1] > 0 and fbj[1] > 0 and d90[1] > 0 else 'NOT SUPPORTED' if d[2] < .20 else 'UNDECIDED')
    V[v] += 1
print(sc, reps, dict(V), flush=True)
