"""t3-replay v6 analysis (PREREG_v6.md). usage:
python analyze_v6.py <jobs_v5> <results_v5> <jobs_v6> <results_v6> <labels...>   (all judge label files of v5 and v6)
Outcome coding = analyze_v5.outcome. v6 arms: BA6 (= v6 'BA', concurrent filler control), SpecS, SpecX. v5 arms B, BA, Hand, AutoS, AutoX
are loaded for inclusion and secondary comparisons. Family inclusion: v5 Hand - B CI low > 0 AND Other <= 25% in v5 B, v5 BA, v6 BA6.
PRIMARY 1 (SpecX - BA6), PRIMARY 2 (SpecS - BA6): mean over included families; verdict = analyze_v5.verdict (HELPS >= .20, CI low > 0,
>= 2 included families with point >= .10, without-J054 CI low > 0, sensitivity (Other = not fixed, all included) >= .10;
DOES NOT HELP if CI high < .10; else UNDECIDED). Secondary: SpecS - AutoS, SpecX - AutoX (cross-run; drift = BA6 - BA),
recovered share vs v5 (Hand - BA), per family, per half; mechanism: share of lessons containing the missing piece (regex, fixed here)."""
import json, sys, os, re, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_v5 as Z
V, A = Z.V, Z.A
ARMS = ['B', 'BA', 'Hand', 'AutoS', 'AutoX', 'BA6', 'SpecS', 'SpecX']; A.ARMS = ARMS; FAMS = Z.FAMS
PIECE = {   # REVIEW_v6 S1: fixed regexes (secondary mechanism metric; primary = blind Haiku coding, analysis/mech_code_v6.py)
    'task_020': r'(?i)microsoft|coursera', 'task_027': r'(?i)microsoft|coursera',
    'task_054': r'(?i:limit increase|credit[- ]limit)[^.]{0,80}(?i:\bfirst\b|\bbefore\b)|(?-i:\bCLI\b)[^.]{0,80}(?i:\bfirst\b|\bbefore\b)|(?i:\bbefore\b)[^.]{0,80}(?i:dispute|replacement)[^.]{0,80}(?i:limit increase|\bCLI\b)',
    'task_061': r'(?i)open[^.]{0,80}(before|first)[^.]{0,80}clos|before clos[^.]{0,80}open|clos[^.]{0,80}(after|only once|only after)[^.]{0,80}open',
    'task_085': r'(?i)\$?\s?50(\.00)?\b[^.]{0,120}\$?\s?500(\.00)?\b|\$?\s?500(\.00)?\b[^.]{0,120}\$?\s?50(\.00)?\b',
    'task_086': r'(?i)\$?\s?50(\.00)?\b[^.]{0,120}\$?\s?500(\.00)?\b|\$?\s?500(\.00)?\b[^.]{0,120}\$?\s?50(\.00)?\b'}
def load(pairs, lps):
    L = {}
    for p in lps: L.update(json.load(open(p)))
    jobs, res = {}, {}; S = collections.defaultdict(list); n = collections.Counter()
    for jp, rp, ren in pairs:
        J = {j['job_id']: j for j in map(json.loads, open(jp))}
        for l in open(rp):
            o = json.loads(l)
            if o.get('kind') == 'error': n['err'] += 1; continue
            if o['job_id'] in J: n['dup'] += o['job_id'] in res; res[o['job_id']] = o
        for k, j in J.items():
            j = dict(j, arm=ren.get(j['arm'], j['arm'])); jobs[k] = j
            if k in res: S[(j['family'], j['ctx_key'], j['arm'])].append(Z.outcome(j, res[k], L))
    return jobs, res, S, n, L
def oth(S, f, a):
    v = [x for (ff, _, aa), xs in S.items() if ff == f and aa == a for x in xs]
    return sum(x == 'Other' for x in v) / max(1, len(v))
if __name__ == '__main__':
    j5, r5, j6, r6 = sys.argv[1:5]
    jobs, res, S, n, L = load([(j5, r5, {}), (j6, r6, {'BA': 'BA6'})], sys.argv[5:])
    n6 = sum(1 for k, j in jobs.items() if j['arm'] in ('BA6', 'SpecS', 'SpecX') and k in res)
    print(f"v6 results {n6}/504; error rows {n['err']}; duplicate rows {n['dup']}")
    CT = V.ctx_table([j for j in jobs.values()])
    f2 = lambda x: 'n/a' if x is None else f'{x:.2f}'
    print('\n== outcome counts per family x arm ==')
    for f in FAMS:
        for a in ARMS:
            c = collections.Counter(x for (ff, _, aa), xs in S.items() if ff == f and aa == a for x in xs)
            print(f"  {f} {a:5s} n={sum(c.values()):3d} " + ' '.join(f'{k}={c[k]}' for k in ('Correct', 'DefRight', 'DefOther', 'Wrong', 'Other', 'Unjudged')) + f'  other={oth(S, f, a):.2f}')
    print('\n== mean fix* per family x arm ==')
    for f in FAMS:
        print(f'  {f} ' + '  '.join(f"{a}={f2(V.fixs([x for (ff, _, aa), xs in S.items() if ff == f and aa == a for x in xs]))}" for a in ARMS))
    inc = []
    print('\n== family inclusion (v5 Hand - B CI low > 0 and Other <= 25% in B, BA, BA6) ==')
    for f in FAMS:
        t = A.boot(S, {f: CT[f]}, lambda s, SS, f=f: A.fam_effect(SS, f, s[f], 'Hand', 'B', score=V.fixs))
        mo = max(oth(S, f, a) for a in ('B', 'BA', 'BA6')); ok = t[1] is not None and t[1] > 0 and mo <= .25
        print(f'  {f}: Hand-B {A.f3(t)}, max Other {mo:.2f} -> {"IN" if ok else "OUT"}')
        if ok: inc.append(f)
    if len(inc) == 0: print('no family qualifies'); sys.exit(0)
    sub = {f: CT[f] for f in inc}; allc = {f: [c for t in CT[f] for c in CT[f][t]] for f in FAMS}
    for a, lab in (('SpecX', 'PRIMARY 1 (SpecX - BA6), lesson from the paired task'), ('SpecS', 'PRIMARY 2 (SpecS - BA6), lesson from the same task')):
        t = A.boot(S, sub, lambda s, SS, a=a: Z.mean_eff(SS, s, a, 'BA6', inc))
        pts = [A.fam_effect(S, f, allc[f], a, 'BA6', score=V.fixs) for f in inc]
        wo = None
        if 'J054' in inc and len(inc) > 1:
            i2 = [f for f in inc if f != 'J054']; wo = A.boot(S, {f: CT[f] for f in i2}, lambda s, SS, a=a, i2=i2: Z.mean_eff(SS, s, a, 'BA6', i2))
        v = Z.verdict(t, pts, wo)
        sens = A.boot(S, sub, lambda s, SS, a=a: Z.mean_eff(SS, s, a, 'BA6', inc, score=Z.fix_all))
        if v == 'HELPS' and (sens[0] is None or sens[0] < .10): v = 'UNDECIDED (sensitivity disagrees)'
        print(f"\n{lab}, mean over {inc} = {A.f3(t)}; family points {[f2(x) for x in pts]}; without J054 {A.f3(wo) if wo else 'n/a'} -> {v}")
        print(f"  sensitivity (Other = not fixed): {A.f3(sens)}")
    i5 = [f for f in inc if f != 'K020']   # REVIEW_v6 S4: v5 inclusion rule (K020 out)
    if len(i5) >= 1 and i5 != inc:
        for a in ('SpecX', 'SpecS'):
            t5 = A.boot(S, {f: CT[f] for f in i5}, lambda s, SS, a=a: Z.mean_eff(SS, s, a, 'BA6', i5))
            p5 = [A.fam_effect(S, f, allc[f], a, 'BA6', score=V.fixs) for f in i5]
            w5 = A.boot(S, {f: CT[f] for f in i5 if f != 'J054'}, lambda s, SS, a=a: Z.mean_eff(SS, s, a, 'BA6', [f for f in i5 if f != 'J054'])) if 'J054' in i5 and len(i5) > 1 else None
            print(f"robustness (v5 rule, K020 out) {a} - BA6 over {i5} = {A.f3(t5)} -> {Z.verdict(t5, p5, w5)}  (if it differs from the primary: 'depends on K020')")
    print('\n== per family vs BA6 (90% CI) ==')
    for f in FAMS:
        print(f'  {f}: ' + '  '.join(f"{a}-BA6 {A.f3(A.boot(S, {f: CT[f]}, lambda s, SS, a=a, f=f: A.fam_effect(SS, f, s[f], a, 'BA6', score=V.fixs)))}" for a in ('SpecS', 'SpecX')))
    sec = lambda a, b: A.f3(A.boot(S, sub, lambda s, SS: Z.mean_eff(SS, s, a, b, inc)))
    print('\nsecondary (included families): SpecS - AutoS', sec('SpecS', 'AutoS'), ' SpecX - AutoX', sec('SpecX', 'AutoX'), ' drift BA6 - BA', sec('BA6', 'BA'),
          ' SpecS - SpecX', sec('SpecS', 'SpecX'))
    dr = A.boot(S, sub, lambda s, SS: Z.mean_eff(SS, s, 'BA6', 'BA', inc))
    bad = dr[0] is not None and (abs(dr[0]) >= .10 or (dr[1] is not None and (dr[1] > 0 or dr[2] < 0)))
    print('drift BA6 - BA =', A.f3(dr), '-> cross-run secondaries NOT interpretable (REVIEW_v6 S6)' if bad else '-> cross-run secondaries usable')
    h = A.boot(S, sub, lambda s, SS: Z.mean_eff(SS, s, 'Hand', 'BA', inc)); print('v5 positive control (Hand - BA) =', A.f3(h))
    if h[0] and h[1] is not None and h[1] > 0:
        for a in ('SpecS', 'SpecX'):
            m = Z.mean_eff(S, {f: allc[f] for f in inc}, a, 'BA6', inc); print(f'  recovered share {a}: {m / h[0]:.2f}')
    print('\n== per lesson half: fix* ==')
    for f in FAMS:
        for a in ('SpecS', 'SpecX'):
            print(f'  {f} {a}: ' + ' '.join(f"{hh}={f2(V.fixs([Z.outcome(j, res[k], L) for k, j in jobs.items() if k in res and j['family'] == f and j['arm'] == a and j.get('lesson_half') == hh]))}" for hh in 'ab'))
    print('\n== mechanism: lessons containing the missing piece (regex fixed in advance) ==')
    for name, p in (('v5', 'run/lessons_v5.json'), ('v6', 'run/lessons_v6.json')):
        LL = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), p)))
        hit = collections.Counter(); tot = collections.Counter()
        for k, v in LL.items():
            t = k.split('|')[0]; tot[t] += 1; hit[t] += bool(re.search(PIECE[t], v['lesson']))
        print(f'  {name}: ' + '  '.join(f'{t[-3:]} {hit[t]}/{tot[t]}' for t in sorted(tot)))
