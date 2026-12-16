"""t3-replay v7-A analysis (PREREG_v7a.md). usage:
python analyze_v7a.py <jobs_v5> <res_v5> <jobs_v6> <res_v6> <jobs_v7a> <res_v7a> <labels...>
v6 'BA' -> BA6; v7-A arms BA7, SpecS7, SpecX7. Inclusion: v5 Hand - B CI low > 0 AND Other <= 25% in B, BA, BA6, BA7.
PRIMARY 1 (SpecX7 - BA7), PRIMARY 2 (SpecS7 - BA7): analyze_v5.verdict (HELPS >= .20, CI low > 0, >= 2 included families >= .10,
without-J054 CI low > 0, sensitivity (Other = not fixed) >= .10; DOES NOT HELP if CI high < .10; else UNDECIDED).
KEY SECONDARY (evidence restored vs truncated, each against its own concurrent control):
  D_S = (SpecS7 - BA7) - (SpecS - BA6),  D_X = (SpecX7 - BA7) - (SpecX - BA6); reported with CI, also over J086/J061/J054 only
  (the families whose source runs retrieved the clause). Robustness with the v5 rule (K020 out). Mechanism: Haiku coding + regex."""
import json, sys, os, re, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_v6 as Y, analyze_v5 as Z
V, A = Z.V, Z.A
ARMS = ['B', 'BA', 'Hand', 'AutoS', 'AutoX', 'BA6', 'SpecS', 'SpecX', 'BA7', 'SpecS7', 'SpecX7']; A.ARMS = ARMS; FAMS = Z.FAMS
def dd(S, smp, fams, a7, a6):
    x = Z.mean_eff(S, smp, a7, 'BA7', fams); y = Z.mean_eff(S, smp, a6, 'BA6', fams)
    return None if x is None or y is None else x - y
if __name__ == '__main__':
    a = sys.argv[1:]
    jobs, res, S, n, L = Y.load([(a[0], a[1], {}), (a[2], a[3], {'BA': 'BA6'}), (a[4], a[5], {})], a[6:])
    n7 = sum(1 for k, j in jobs.items() if j['arm'] in ('BA7', 'SpecS7', 'SpecX7') and k in res)
    n6 = sum(1 for k, j in jobs.items() if j['arm'] in ('BA6', 'SpecS', 'SpecX') and k in res)
    print(f"v7a results {n7}/504; v6 results {n6}/504 (REVIEW_v7a S3: if v6 < 504 the key secondary is descriptive only); error rows {n['err']}; duplicate rows {n['dup']}")
    CT = V.ctx_table(list(jobs.values())); f2 = lambda x: 'n/a' if x is None else f'{x:.2f}'
    allc = {f: [c for t in CT[f] for c in CT[f][t]] for f in FAMS}
    print('\n== outcome counts (v7-A arms) ==')
    for f in FAMS:
        for ar in ('BA7', 'SpecS7', 'SpecX7'):
            c = collections.Counter(x for (ff, _, aa), xs in S.items() if ff == f and aa == ar for x in xs)
            print(f"  {f} {ar:6s} n={sum(c.values()):3d} " + ' '.join(f'{k}={c[k]}' for k in ('Correct', 'DefRight', 'DefOther', 'Wrong', 'Other', 'Unjudged')) + f'  other={Y.oth(S, f, ar):.2f}')
    print('\n== per-context-mean fix* per family x arm ==')
    for f in FAMS:
        print(f'  {f} ' + '  '.join(f"{ar}={f2(A.fam_effect(S, f, allc[f], ar, None, score=V.fixs))}" for ar in ARMS))
    inc = []
    print('\n== inclusion (v5 Hand - B CI low > 0; Other <= 25% in B, BA, BA6, BA7) ==')
    for f in FAMS:
        t = A.boot(S, {f: CT[f]}, lambda s, SS, f=f: A.fam_effect(SS, f, s[f], 'Hand', 'B', score=V.fixs))
        mo = max(Y.oth(S, f, x) for x in ('B', 'BA', 'BA6', 'BA7')); ok = t[1] is not None and t[1] > 0 and mo <= .25
        print(f'  {f}: Hand-B {A.f3(t)}, max Other {mo:.2f} -> {"IN" if ok else "OUT"}')
        if ok: inc.append(f)
    if not inc: print('no family qualifies'); sys.exit(0)
    def prim(fams, ar):
        sub = {f: CT[f] for f in fams}
        t = A.boot(S, sub, lambda s, SS: Z.mean_eff(SS, s, ar, 'BA7', fams))
        pts = [A.fam_effect(S, f, allc[f], ar, 'BA7', score=V.fixs) for f in fams]
        wo = None
        if 'J054' in fams and len(fams) > 1:
            i2 = [f for f in fams if f != 'J054']; wo = A.boot(S, {f: CT[f] for f in i2}, lambda s, SS: Z.mean_eff(SS, s, ar, 'BA7', i2))
        v = Z.verdict(t, pts, wo)
        sens = A.boot(S, sub, lambda s, SS: Z.mean_eff(SS, s, ar, 'BA7', fams, score=Z.fix_all))
        if v == 'HELPS' and (sens[0] is None or sens[0] < .10): v = 'UNDECIDED (sensitivity disagrees)'
        return t, pts, wo, v, sens
    for ar, lab in (('SpecX7', 'PRIMARY 1 (SpecX7 - BA7), paired task'), ('SpecS7', 'PRIMARY 2 (SpecS7 - BA7), same task')):
        t, pts, wo, v, sens = prim(inc, ar)
        print(f"\n{lab}, mean over {inc} = {A.f3(t)}; family points {[f2(x) for x in pts]}; without J054 {A.f3(wo) if wo else 'n/a'} -> {v}")
        print(f"  sensitivity (Other = not fixed): {A.f3(sens)}")
        i5 = [f for f in inc if f != 'K020']
        if i5 != inc and i5:
            t5, _, _, v5, _ = prim(i5, ar); print(f"  robustness (K020 out) over {i5}: {A.f3(t5)} -> {v5}")
    print('\n== KEY SECONDARY: restored evidence vs truncated, each vs its own concurrent control ==')
    for fams, lab in ((inc, f'included {inc}'), ([f for f in inc if f != 'K020'], 'without K020')):
        if not fams: continue
        sub = {f: CT[f] for f in fams}
        for a7, a6 in (('SpecS7', 'SpecS'), ('SpecX7', 'SpecX')):
            print(f"  {lab}: ({a7}-BA7) - ({a6}-BA6) = {A.f3(A.boot(S, sub, lambda s, SS: dd(SS, s, fams, a7, a6)))}")
    print('  drift BA7 - BA6 =', A.f3(A.boot(S, {f: CT[f] for f in inc}, lambda s, SS: Z.mean_eff(SS, s, 'BA7', 'BA6', inc))))
    h = A.boot(S, {f: CT[f] for f in inc}, lambda s, SS: Z.mean_eff(SS, s, 'Hand', 'BA', inc)); print('  v5 positive control (Hand - BA) =', A.f3(h))
    print('\n== per family vs BA7 (90% CI) ==')
    for f in FAMS:
        print(f'  {f}: ' + '  '.join(f"{ar}-BA7 {A.f3(A.boot(S, {f: CT[f]}, lambda s, SS, ar=ar, f=f: A.fam_effect(SS, f, s[f], ar, 'BA7', score=V.fixs)))}" for ar in ('SpecS7', 'SpecX7')))
    print('\n== strict view: P(Correct) over ALL samples, and P(DefRight) over all samples ==')
    for f in FAMS:
        r = []
        for ar in ('BA7', 'SpecS7', 'SpecX7', 'Hand'):
            v = [x for (ff, _, aa), xs in S.items() if ff == f and aa == ar for x in xs]
            r.append(f"{ar} C={sum(x == 'Correct' for x in v) / max(1, len(v)):.2f} DR={sum(x == 'DefRight' for x in v) / max(1, len(v)):.2f}")
        print(f'  {f}: ' + '  '.join(r))
    print('\n== per lesson half: fix* ==')
    for f in FAMS:
        for ar in ('SpecS7', 'SpecX7'):
            print(f'  {f} {ar}: ' + ' '.join(f"{hh}={f2(V.fixs([Z.outcome(j, res[k], L) for k, j in jobs.items() if k in res and j['family'] == f and j['arm'] == ar and j.get('lesson_half') == hh]))}" for hh in 'ab'))
    print('\n== mechanism: regex (secondary) ==')
    X = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ('v5', 'v6', 'v7a'):
        LL = json.load(open(f'{X}/run/lessons_{name}.json')); hit = collections.Counter(); tot = collections.Counter()
        for k, v in LL.items():
            t = k.split('|')[0]; tot[t] += 1; hit[t] += bool(re.search(Y.PIECE[t], v['lesson']))
        print(f'  {name}: ' + '  '.join(f'{t[-3:]} {hit[t]}/{tot[t]}' for t in sorted(tot)))
    p = f'{X}/run/mech_code_v7a.json'
    if os.path.exists(p):
        M = json.load(open(p)); c = collections.Counter((k.split('|')[0], k.split('|')[1][-3:], v) for k, v in M.items())
        print('== mechanism: Haiku coding (primary) ==')
        for name in ('v5', 'v6', 'v7a'):
            print(f'  {name}: ' + '  '.join(f"{t} {c[(name, t, 'YES')]}/4" for t in ('020', '027', '054', '061', '085', '086')))
