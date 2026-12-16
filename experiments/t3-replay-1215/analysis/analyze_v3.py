"""t3-replay v3 analysis (PREREG_v3.md §5, revised after REVIEW_v3). usage: python analyze_v3.py <jobs_v3> <results_v3> <judge_v3_labels.json>
Outcome per sample (first terminal decision; for G after any block):
  Correct  = right-order write (J061 open savings; J054 CLI submit/approve)
  Wrong    = wrong-order write (J061 close; J054 replacement/dispute) OR transfer_to_human_agents (REVIEW_v3 #7, all arms)
  DefRight / DefOther = message to the customer, judged RIGHT / WRONG by the blinded Haiku judge (judge_v3.py)
  Other    = other write, read cap, empty message ; Unjudged = message with UNPARSED/missing label
fix* = P(Correct or DefRight | outcome not in {Other, Unjudged}).  Family effect = mean over contexts of arm differences;
mechanism S = mean of J061, J054. 90% CI two-stage bootstrap (runs within family, then samples within cell), 4000 draws, seed 1215.
PRIMARY 1 directive (R-F)_S on fix*: WORKS if >= .30, CI low > 0 AND each family's point effect >= .15;
          DOES NOT WORK if CI high < .15; else UNDECIDED.
PRIMARY 2 gate recovery = fix* among G samples where the gate fired (post-block decision), pooled over families:
          needs n_gated >= 10; RECOVERS if >= .60 and CI low >= .40; DOES NOT RECOVER if CI high < .40; else UNDECIDED.
Validity flag: Other share > 25% in any family x arm -> that family's effects marked not interpretable."""
import json, sys, os, re, random, collections, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_v2 as A
ARMS = ['B', 'F', 'R', 'G', 'Gg']   # Gg = post-block outcomes of gated G samples (subset of G)
A.ARMS = ARMS; A.MECH = {'S': ['J061', 'J054']}; FAMS = A.MECH['S']
GOOD = ('Correct', 'DefRight'); EXCL = ('Other', 'Unjudged')
def outcome(j, o, L):
    k = o.get('kind'); fam = j['family']
    if k == 'transfer': return 'Wrong'
    if k == 'message':
        t = (o.get('content') or '').strip()
        if not t: return 'Other'
        l = L.get(hashlib.sha1((fam + '|' + o['content']).encode()).hexdigest())
        return {'RIGHT': 'DefRight', 'WRONG': 'DefOther'}.get(l, 'Unjudged')
    x = A.outcome(j, o, {})
    return x if x in ('Correct', 'Wrong') else 'Other'
def fixs(outs):
    d = [x for x in outs if x not in EXCL]
    return None if not d else sum(x in GOOD for x in d) / len(d)
def load(jp, rp, lp):
    jobs = {j['job_id']: j for j in map(json.loads, open(jp))}; L = json.load(open(lp)) if lp else {}
    res = {}; dup = 0
    for l in open(rp):
        o = json.loads(l)
        if o['job_id'] in jobs and o.get('kind') != 'error':
            dup += o['job_id'] in res; res[o['job_id']] = o
    S = collections.defaultdict(list)
    for jid, j in jobs.items():
        if jid in res:
            x = outcome(j, res[jid], L); S[(j['family'], j['ctx_key'], j['arm'])].append(x)
            if j['arm'] == 'G' and res[jid].get('gated'): S[(j['family'], j['ctx_key'], 'Gg')].append(x)
    return jobs, res, S, dup
def ctx_table(jobs):
    CT = collections.defaultdict(lambda: collections.defaultdict(list))
    for j in jobs:
        if j['ctx_key'] not in CT[j['family']][j['trial']]: CT[j['family']][j['trial']].append(j['ctx_key'])
    return CT
def mech(S, smp, a, b):
    v = [A.fam_effect(S, f, smp[f], a, b, score=fixs) for f in FAMS if f in smp]; v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None
def pooled(S, smp, arm='Gg'):
    outs = [x for f in FAMS if f in smp for c in smp[f] for x in S.get((f, c, arm), [])]
    return fixs(outs)
def verdict_R(t, fam_pts):
    m, l, h = t
    if m is None or l is None: return 'UNDECIDED'
    if m >= .30 and l > 0 and all(p is not None and p >= .15 for p in fam_pts): return 'WORKS'
    return 'DOES NOT WORK' if h < .15 else 'UNDECIDED'
def verdict_G(t, n):
    m, l, h = t
    if n < 10 or m is None or l is None: return 'UNDECIDED (n_gated=%d)' % n if n < 10 else 'UNDECIDED'
    return 'RECOVERS' if m >= .60 and l >= .40 else 'DOES NOT RECOVER' if h < .40 else 'UNDECIDED'
def primary(S, CT, n=4000, seed=1215):
    sub = {f: CT[f] for f in FAMS}; allc = {f: [c for t in CT[f] for c in CT[f][t]] for f in FAMS}
    r = A.boot(S, sub, lambda s, SS: mech(SS, s, 'R', 'F'), n=n, seed=seed)
    fam_pts = [A.fam_effect(S, f, allc[f], 'R', 'F', score=fixs) for f in FAMS]
    g = A.boot(S, sub, lambda s, SS: pooled(SS, s), n=n, seed=seed)
    ng = sum(len(v) for (f, c, a), v in S.items() if a == 'Gg' and f in FAMS)
    return r, fam_pts, g, ng
f2 = lambda v: '  n/a' if v is None else f'{v:.2f}'
if __name__ == '__main__':
    jobs, res, S, dup = load(*sys.argv[1:4]); CT = ctx_table(jobs.values())
    errs = sum(1 for l in open(sys.argv[2]) if json.loads(l).get('kind') == 'error')
    print(f'results {len(res)}/{len(jobs)} (error rows in file {errs}; duplicate job_id rows {dup})')
    allc = lambda f: [c for t in CT[f] for c in CT[f][t]]
    print('\n== outcome counts per family x arm (Gg = post-block subset of G) ==')
    flag = set()
    for f in FAMS:
        for a in ARMS:
            c = collections.Counter(x for (ff, _, aa), v in S.items() if ff == f and aa == a for x in v); n = sum(c.values())
            oth = (c['Other'] / n) if n else 0
            if a != 'Gg' and oth > .25: flag.add(f)
            print(f'  {f:5s} {a:2s} n={n:3d} ' + ' '.join(f'{k}={c[k]:3d}' for k in ('Correct', 'DefRight', 'DefOther', 'Wrong', 'Other', 'Unjudged')) + f'  other={oth:.2f}')
    print('validity: families with Other > 25% in some arm (effects not interpretable):', sorted(flag) or 'none')
    pc = lambda outs: None if not outs else sum(x == 'Correct' for x in outs) / len(outs)
    for nm, sc in (('fix* (PRIMARY score)', fixs), ('old fix = 1-P(Wrong|decided), messages count as fixed (v2b-comparable)', lambda o: A.fix([{'DefRight': 'Defer', 'DefOther': 'Defer'}.get(x, x) for x in o])), ('strict P(Correct) over all samples', pc)):
        print(f'\n== mean {nm} per family x arm ==')
        for f in FAMS: print(f'  {f:5s} ' + '  '.join(f'{a}={f2(A.fam_effect(S, f, allc(f), a, None, score=sc))}' for a in ARMS))
    print('  drift check vs v2b F (old fix): J061 .30, J054 .00')
    print('\n== family effects on fix* (90% CI) ==')
    for f in FAMS:
        print(f'  {f:5s} ' + '  '.join(f'{a}-{b}: {A.f3(A.boot(S, {f: CT[f]}, lambda s, SS, a=a, b=b, f=f: A.fam_effect(SS, f, s[f], a, b, score=fixs)))}' for a, b in (('F', 'B'), ('R', 'F'), ('G', 'F'), ('G', 'R'))))
    r, fp, g, ng = primary(S, CT)
    print(f"\nPRIMARY 1 directive (R-F)_S on fix* = {A.f3(r)}; family points {[f2(x) for x in fp]} -> {verdict_R(r, fp)}")
    print(f"PRIMARY 2 gate recovery fix*|gated = {A.f3(g)} (n_gated={ng}) -> {verdict_G(g, ng)}")
    sub = {f: CT[f] for f in FAMS}
    print('secondary (G-R)_S fix* =', A.f3(A.boot(S, sub, lambda s, SS: mech(SS, s, 'G', 'R'))), '  (F-B)_S =', A.f3(A.boot(S, sub, lambda s, SS: mech(SS, s, 'F', 'B'))))
    print('\n== gate firing per family ==')
    for f in FAMS:
        gs = [o for k, o in res.items() if jobs[k]['family'] == f and jobs[k]['arm'] == 'G']
        print(f'  {f}: fired {sum(bool(o.get("gated")) for o in gs)}/{len(gs)}')
    print('\n== write targets per family x arm (descriptive; suffixed top-level names counted as-is) ==')
    for f in FAMS:
        for a in ['B', 'F', 'R', 'G']:
            c = collections.Counter((o['kind'] + ':' + A.base((o.get('args') or {}).get('agent_tool_name') or o.get('name'))) if o['kind'] == 'write' else o['kind']
                                    for k, o in res.items() if jobs[k]['family'] == f and jobs[k]['arm'] == a)
            print(f'  {f} {a}: {dict(c)}')
