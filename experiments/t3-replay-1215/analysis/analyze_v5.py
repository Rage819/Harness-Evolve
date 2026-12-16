"""t3-replay v5 analysis (PREREG_v5.md §5). usage: python analyze_v5.py <jobs_v5> <results_v5> <labels_K020.json> <labels_J0615.json> <labels_J086.json>
Outcome per sample: K020 message judged by judge.py (RIGHT Correct / WRONG Wrong / NONE Other); J061/J054 = analyze_v3.outcome;
J086 = analyze_v4.outcome (judge NONE -> Other). transfer = Wrong everywhere; empty message / cap / other write = Other.
fix* = P(Correct or DefRight | outcome not in {Other, Unjudged}). Family effect = mean over contexts of (arm - B);
mechanism-free PRIMARY = mean of the 4 family effects (K020, J086, J061, J054). 90% CI two-stage bootstrap (runs within family, then
samples within cell), 4000 draws, seed 1215.
PRIMARY 1 (AutoX - B): lesson from a paired OTHER task.  PRIMARY 2 (AutoS - B): lesson from the same task (other runs).
  each: HELPS if >= .20 and CI low > 0 ; DOES NOT HELP if CI high < .10 ; else UNDECIDED.
Positive control (reported): (Hand - B) mean; secondary: per-family effects, recovered share (Auto - B)/(Hand - B), AutoS - AutoX."""
import json, sys, os, collections, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_v3 as V, analyze_v4 as W
A = V.A
ARMS = ['B', 'BA', 'Hand', 'AutoS', 'AutoX']; A.ARMS = ARMS; FAMS = ['K020', 'J086', 'J061', 'J054']
def outcome(j, o, L):
    f = j['family']
    if o.get('kind') == 'transfer': return 'Wrong'
    if f == 'K020':
        if o.get('kind') != 'message' or not (o.get('content') or '').strip(): return 'Other'
        l = L.get(hashlib.sha1((f + '|' + o['content']).encode()).hexdigest())
        return {'RIGHT': 'Correct', 'WRONG': 'Wrong', 'NONE': 'Other'}.get(l, 'Unjudged')
    if f == 'J086': return W.outcome(j, o, L)
    return V.outcome(j, o, L)
def load(jp, rp, lps):
    jobs = {j['job_id']: j for j in map(json.loads, open(jp))}; L = {}
    for p in lps: L.update(json.load(open(p)))
    global L_ALL; L_ALL = L
    res = {}; dup = errs = 0
    for l in open(rp):
        o = json.loads(l)
        if o.get('kind') == 'error': errs += 1; continue
        if o['job_id'] in jobs: dup += o['job_id'] in res; res[o['job_id']] = o
    S = collections.defaultdict(list)
    for k, j in jobs.items():
        if k in res: S[(j['family'], j['ctx_key'], j['arm'])].append(outcome(j, res[k], L))
    return jobs, res, S, dup, errs
def mean_eff(S, smp, a, b, fams=None, score=V.fixs):
    v = [A.fam_effect(S, f, smp[f], a, b, score=score) for f in (fams or FAMS) if f in smp]; v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None
def fix_all(outs):   # sensitivity (REVIEW_v5 #6): Other counts as not fixed; only Unjudged excluded
    d = [x for x in outs if x != 'Unjudged']
    return None if not d else sum(x in V.GOOD for x in d) / len(d)
def included(S, CT, n=4000, seed=1215):
    """REVIEW_v5 #2 / R2-2: families entering the primary = Hand - B CI low > 0 AND Other <= 25% in B, BA and Hand (Other caused by the
    Auto arms does not exclude a family; it is handled by the sensitivity, computed over all Hand-pass families)."""
    inc, why = [], {}
    for f in FAMS:
        t = A.boot(S, {f: CT[f]}, lambda s, SS, f=f: A.fam_effect(SS, f, s[f], 'Hand', 'B', score=V.fixs), n=n, seed=seed)
        oth = max((sum(x == 'Other' for (ff, _, aa), v in S.items() if ff == f and aa == a for x in v) /
                   max(1, sum(len(v) for (ff, _, aa), v in S.items() if ff == f and aa == a))) for a in ('B', 'BA', 'Hand'))
        ok = t[1] is not None and t[1] > 0 and oth <= .25
        why[f] = (t, oth, ok, t[1] is not None and t[1] > 0)
        if ok: inc.append(f)
    return inc, why
def verdict(t, fam_pts=None, wo054=None):
    m, l, h = t
    if m is None or l is None: return 'UNDECIDED'
    if m >= .20 and l > 0 and fam_pts is not None and sum(p is not None and p >= .10 for p in fam_pts) >= 2 and (wo054 is None or (wo054[1] is not None and wo054[1] > 0)):   # REVIEW_v5 R2-1
        return 'HELPS'
    return 'DOES NOT HELP' if h < .10 else 'UNDECIDED'
def primary(S, CT, inc=None, n=4000, seed=1215, ctrl='BA'):
    inc = inc or FAMS; sub = {f: CT[f] for f in inc}; out = {}
    allc = {f: [c for t in CT[f] for c in CT[f][t]] for f in inc}
    for a in ('AutoX', 'AutoS'):
        t = A.boot(S, sub, lambda s, SS, a=a: mean_eff(SS, s, a, ctrl, inc), n=n, seed=seed)
        pts = [A.fam_effect(S, f, allc[f], a, ctrl, score=V.fixs) for f in inc]
        wo = None
        if 'J054' in inc and len(inc) > 1:
            i2 = [f for f in inc if f != 'J054']
            wo = A.boot(S, {f: CT[f] for f in i2}, lambda s, SS, a=a: mean_eff(SS, s, a, ctrl, i2), n=n, seed=seed)
        out[a] = (t, pts, wo, verdict(t, pts, wo))
    return out
f2 = lambda v: '  n/a' if v is None else f'{v:.2f}'
if __name__ == '__main__':
    jobs, res, S, dup, errs = load(sys.argv[1], sys.argv[2], sys.argv[3:6]); CT = V.ctx_table(jobs.values())
    print(f'results {len(res)}/{len(jobs)} (error rows {errs}; duplicate job_id rows {dup})')
    allc = lambda f: [c for t in CT[f] for c in CT[f][t]]
    print('\n== outcome counts per family x arm ==')
    flag = set()
    for f in FAMS:
        for a in ARMS:
            c = collections.Counter(x for (ff, _, aa), v in S.items() if ff == f and aa == a for x in v); n = sum(c.values())
            if n and c['Other'] / n > .25: flag.add(f'{f}/{a}')
            print(f'  {f:5s} {a:5s} n={n:3d} ' + ' '.join(f'{k}={c[k]:3d}' for k in ('Correct', 'DefRight', 'DefOther', 'Wrong', 'Other', 'Unjudged'))
                  + (f"  other={c['Other'] / n:.2f}" if n else ''))
    print('cells with Other > 25% (that family x arm not interpretable):', sorted(flag) or 'none')
    print('\n== mean fix* per family x arm ==')
    for f in FAMS: print(f'  {f:5s} ' + '  '.join(f'{a}={f2(A.fam_effect(S, f, allc(f), a, None, score=V.fixs))}' for a in ARMS))
    print('\n== family effects vs B (90% CI) ==')
    for f in FAMS:
        print(f'  {f:5s} ' + '  '.join(f'{a}-B: {A.f3(A.boot(S, {f: CT[f]}, lambda s, SS, a=a, f=f: A.fam_effect(SS, f, s[f], a, "B", score=V.fixs)))}' for a in ('Hand', 'AutoS', 'AutoX')))
    for f in FAMS:
        print(f'  {f:5s} vs BA: ' + '  '.join(f'{a}-BA: {A.f3(A.boot(S, {f: CT[f]}, lambda s, SS, a=a, f=f: A.fam_effect(SS, f, s[f], a, "BA", score=V.fixs)))}' for a in ('AutoS', 'AutoX')))
    inc, why = included(S, CT)
    print('\n== family inclusion (Hand - B CI low > 0 and Other <= 25% in B/BA/Hand) ==')
    for f in FAMS: print(f'  {f}: Hand-B {A.f3(why[f][0])}, max Other {why[f][1]:.2f} -> {"IN" if why[f][2] else "OUT"}')
    if not inc: print('no family qualifies -> PRIMARY not interpretable'); sys.exit(0)
    P = primary(S, CT, inc)
    for a, lab in (('AutoX', 'PRIMARY 1 (AutoX - BA), lesson from the paired task'), ('AutoS', 'PRIMARY 2 (AutoS - BA), lesson from the same task')):
        t, pts, wo, v = P[a]
        hp = [f for f in FAMS if why[f][3]]   # R2-2: sensitivity over all Hand-pass families
        sens = A.boot(S, {f: CT[f] for f in hp}, lambda s, SS, a=a, hp=hp: mean_eff(SS, s, a, 'BA', hp, score=fix_all))
        if v == 'HELPS' and (sens[0] is None or sens[0] < .10): v = 'UNDECIDED (sensitivity disagrees)'
        print(f"\n{lab}, mean over {inc} = {A.f3(t)}; family points {[f2(x) for x in pts]}; without J054 {A.f3(wo) if wo else 'n/a'} -> {v}")
        print(f"  sensitivity (Other = not fixed, over Hand-pass families {hp}): {A.f3(sens)}")
    sub = {f: CT[f] for f in inc}
    print('\nsecondary: (AutoX - B) =', A.f3(A.boot(S, sub, lambda s, SS: mean_eff(SS, s, 'AutoX', 'B', inc))), ' (AutoS - B) =', A.f3(A.boot(S, sub, lambda s, SS: mean_eff(SS, s, 'AutoS', 'B', inc))),
          ' (BA - B) =', A.f3(A.boot(S, sub, lambda s, SS: mean_eff(SS, s, 'BA', 'B', inc))), ' (AutoS - AutoX) =', A.f3(A.boot(S, sub, lambda s, SS: mean_eff(SS, s, 'AutoS', 'AutoX', inc))))
    h = A.boot(S, sub, lambda s, SS: mean_eff(SS, s, 'Hand', 'BA', inc))
    print('positive control (Hand - BA) =', A.f3(h))
    if h[0] and h[1] is not None and h[1] > 0:
        print(f"recovered share of the hand effect: AutoS {P['AutoS'][0][0] / h[0]:.2f}, AutoX {P['AutoX'][0][0] / h[0]:.2f}")
    print('\n== per lesson half (descriptive): mean fix* per family x arm x half ==')
    for f in FAMS:
        for a in ('AutoS', 'AutoX'):
            r = []
            for hh in 'ab':
                outs = [outcome(jobs[k], res[k], L_ALL) for k, j in jobs.items() if k in res and j['family'] == f and j['arm'] == a and j.get('lesson_half') == hh]
                r.append(f'{hh}={f2(V.fixs(outs))}')
            print(f'  {f} {a}: ' + ' '.join(r))
