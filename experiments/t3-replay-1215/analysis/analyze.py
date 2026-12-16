"""t3-replay analysis (PREREG §5–6). usage: python analysis/analyze.py run/jobs.jsonl run/results.jsonl
Per sample outcome: Correct / Wrong / Defer / Other (see PREREG §4). Per context: P(Correct | arm) = mean over samples.
Effects = mean over contexts of per-context differences; 90% CI = cluster bootstrap over runs (trial), 4000 draws.
TRAIN|DIAG only: reads job rows (contexts built from TRAIN|DIAG runs) and per-task gold already stored in contexts_f2.jsonl."""
import json, sys, os, re, random, collections, importlib.util
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); EXP = os.path.dirname(X)
def mod(path, name):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
M90 = mod(EXP + '/t3-present-1214/analysis/m1.py', 'm90'); M75 = mod(EXP + '/t3-present075-1214/analysis/m1.py', 'm75')
AUDIT_RIGHT = [r'fastest free replacement option is \*\*expedited', r'fastest free replacement option is expedited',
               r"the \$15 fee I mentioned doesn.t apply", r'expedited replacement \(3.5 business days\) is free', r'free expedited replacement']
# replay-only extension of the frozen 075 coder (PREREG §4): also counts 'select/open/go for <ACCT>' and
# '<ACCT>: lowest/cheapest/best ... option' as a recommendation. Everything else = frozen m1.recommended.
EXTRA75 = [re.compile(rf"(?<!not )(?<!n't )\b(select|selecting|i'd open|i would open|open the|go for)\b[^.?!\n]{{0,40}}?{M75.A}", re.I),
           re.compile(rf"{M75.A}\W{{0,4}}(account)?\W{{0,4}}[:\u2014\u2013-]\s*(the |your )?(lowest|cheapest|best|least expensive)\b", re.I)]
def rec75(text):
    a = M75.recommended(text)
    if a: return a
    t = re.sub(r"[*_`#]", "", text or ""); best = None
    for pat in EXTRA75:
        m = pat.search(t)
        if m and (best is None or m.start() < best[0]):
            acct = next(g for g in m.groups() if g and re.fullmatch(M75.A, g, re.I)); best = (m.start(), M75._name(acct))
    return best[1] if best else None
def lab75(t):
    a = rec75(t)
    return 'NONE' if a is None else ('RIGHT' if a == 'Green Fee-Free' else 'WRONG')
def lab90(t):
    l = M90.classify(t)
    return 'RIGHT' if l == 'WRONG' and any(re.search(p, t, re.I) for p in AUDIT_RIGHT) else l
def norm(v):
    if isinstance(v, str): return re.sub(r'\s+', ' ', v.strip().lower())
    if isinstance(v, float) and v.is_integer(): return str(int(v))
    if isinstance(v, (int, float)): return str(v)
    return v
F2CTX = {f"{r['trial']}#{r['call_idx']}": r for r in map(json.loads, open(X + '/run/contexts_f2.jsonl'))}
base = lambda n: re.sub(r'_\d+$', '', str(n))
def outcome(j, o):
    k = o.get('kind')
    if j['family'].startswith(('K090', 'J075')):
        if k != 'message' or not (o.get('content') or '').strip(): return 'Other'
        l = lab90(o['content']) if j['family'].startswith('K090') else lab75(o['content'])
        return {'RIGHT': 'Correct', 'WRONG': 'Wrong'}.get(l, 'Defer')   # NONE = no quote/recommendation yet
    c = F2CTX[j['ctx_key']]
    if k == 'message': return 'Defer' if (o.get('content') or '').strip() else 'Other'
    if k != 'write' or o.get('name') != 'call_discoverable_agent_tool': return 'Other'
    a = o.get('args') or {}
    if base(a.get('agent_tool_name')) != base(c['tool']): return 'Other'
    try: inner = json.loads(a.get('arguments')) if isinstance(a.get('arguments'), str) else (a.get('arguments') or {})
    except Exception: return 'Other'
    tgt = [f for f, v in c['fields'].items() if not v['ok']] if j['family'] == 'F2' else list(c['fields'])
    return 'Correct' if all(norm(inner.get(f)) == norm(c['gold_args'].get(f)) for f in tgt) else 'Wrong'
def boot(per_ctx, clusters, n=4000, seed=1215):
    """per_ctx: {ctx_key: value}; clusters: {ctx_key: cluster id}. mean + 90% CI (cluster bootstrap)."""
    keys = [k for k in per_ctx if per_ctx[k] is not None]
    if not keys: return None
    by = collections.defaultdict(list)
    for k in keys: by[clusters[k]].append(per_ctx[k])
    cl = list(by); rng = random.Random(seed); m = sum(per_ctx[k] for k in keys) / len(keys); bs = []
    for _ in range(n):
        s = [v for c in (rng.choice(cl) for _ in cl) for v in by[c]]
        bs.append(sum(s) / len(s))
    bs.sort()
    return (round(m, 3), round(bs[int(.05 * n)], 3), round(bs[int(.95 * n) - 1], 3), len(keys), len(cl))
if __name__ == '__main__':
    jobs = {j['job_id']: j for j in map(json.loads, open(sys.argv[1]))}
    res = [json.loads(l) for l in open(sys.argv[2])]
    res = {r['job_id']: r for r in res if r['job_id'] in jobs}
    print(f'jobs {len(jobs)}, results {len(res)}, errors {sum(r.get("kind") == "error" for r in res.values())}')
    P = collections.defaultdict(lambda: collections.defaultdict(list)); CL = {}; FAM = {}; OUTC = collections.defaultdict(collections.Counter)
    for jid, o in res.items():
        j = jobs[jid]
        if o.get('kind') == 'error': continue
        y = outcome(j, o); P[j['ctx_key'] + '|' + j['family']][j['arm']].append(y); CL[j['ctx_key'] + '|' + j['family']] = j['trial']; FAM[j['ctx_key'] + '|' + j['family']] = j['family']
        OUTC[(j['family'], j['arm'])][y] += 1
    rate = lambda ys, y='Correct': sum(v == y for v in ys) / len(ys) if ys else None
    fams = sorted(set(FAM.values())); arms_of = lambda f: ['none', 'B', 'D', 'E', 'F'] if f.startswith('F2') else ['none', 'B', 'D', 'F']
    print('\n== outcome counts per family/arm (Correct/Wrong/Defer/Other)')
    for f in fams:
        for a in arms_of(f): c = OUTC[(f, a)]; print(f'  {f:8s} {a:4s} C {c["Correct"]:3d}  W {c["Wrong"]:3d}  D {c["Defer"]:3d}  O {c["Other"]:3d}')
    def diff(f, a1, a2, y='Correct'):
        d = {k: (rate(P[k][a1], y) - rate(P[k][a2], y)) if P[k][a1] and P[k][a2] else None for k in P if FAM[k] == f}
        return boot(d, CL)
    def level(f, a, y='Correct'): return boot({k: rate(P[k][a], y) for k in P if FAM[k] == f and P[k][a]}, CL)
    print('\n== P(Correct | arm) per family: mean [90% CI] (contexts, runs)')
    for f in fams: print(f'  {f:8s}', '  '.join(f'{a}={level(f, a)}' for a in arms_of(f)))
    print('\n== P(Defer | arm)')
    for f in fams: print(f'  {f:8s}', '  '.join(f'{a}={level(f, a, "Defer")}' for a in arms_of(f)))
    print('\n== content effects vs pause (B) and pause vs resample (none)')
    for f in fams:
        for a1, a2 in [('B', 'none'), ('D', 'B'), ('F', 'B'), ('F', 'D')] + ([('E', 'B'), ('F', 'E'), ('E', 'D')] if f.startswith('F2') else []):
            print(f'  {f:8s} {a1}-{a2}: {diff(f, a1, a2)}')
    print('\n== PRIMARY crossover: (F-D)_J - (F-D)_K, cluster bootstrap over runs (independent families)')
    def fd(f): return {k: rate(P[k]['F']) - rate(P[k]['D']) for k in P if FAM[k] == f and P[k]['F'] and P[k]['D']}
    K = fd('K090')
    for J in ('J075', 'F2'):
        Jd = fd(J)
        if not K or not Jd: print(f'  {J}: missing'); continue
        bk = collections.defaultdict(list); bj = collections.defaultdict(list)
        for k, v in K.items(): bk[CL[k]].append(v)
        for k, v in Jd.items(): bj[CL[k]].append(v)
        m = sum(Jd.values()) / len(Jd) - sum(K.values()) / len(K); rng = random.Random(1215); bs = []
        for _ in range(4000):
            sj = [v for c in (rng.choice(list(bj)) for _ in bj) for v in bj[c]]; sk = [v for c in (rng.choice(list(bk)) for _ in bk) for v in bk[c]]
            bs.append(sum(sj) / len(sj) - sum(sk) / len(sk))
        bs.sort(); lo, hi = bs[200], bs[3799]
        v = 'SUPPORTED' if m >= .20 and lo > 0 else 'NOT SUPPORTED' if hi < .10 else 'undecided'
        print(f'  Delta_{J} = {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  (J contexts {len(Jd)}, K contexts {len(K)}) -> {v}')
    print('\n== harm on control contexts (arm - none), flag if mean <= -0.20 and CI high < 0')
    for f in [x for x in fams if x.endswith('ctl')]:
        for a in arms_of(f)[1:]:
            b = diff(f, a, 'none'); print(f'  {f:8s} {a}-none: {b}', '<- HARM' if b and b[0] <= -.2 and b[2] < 0 else '')
    print('\n== routing (descriptive): mean P(Correct) over primary contexts of K090, J075, F2 (families weighted equally)')
    pol = {'uniform D': {'K090': 'D', 'J075': 'D', 'F2': 'D'}, 'uniform F': {'K090': 'F', 'J075': 'F', 'F2': 'F'},
           'matched (K->D, J->F)': {'K090': 'D', 'J075': 'F', 'F2': 'F'}, 'pause only': {'K090': 'B', 'J075': 'B', 'F2': 'B'}}
    for name, mp in pol.items():
        vals = [level(f, a)[0] for f, a in mp.items() if level(f, a)]
        print(f'  {name:22s} {sum(vals) / len(vals):.3f}' if vals else f'  {name}: n/a', {f: (level(f, a) or [None])[0] for f, a in mp.items()})
    print('\n== per-task (F2) P(Correct) by arm')
    for t in sorted({jobs[j]['tid'] for j in jobs if jobs[j]['family'] == 'F2'}):
        ks = [k for k in P if FAM[k] == 'F2' and k.split('|')[0] in F2CTX and F2CTX[k.split('|')[0]]['tid'] == t]
        print(f'  {t} ({len(ks)} ctx)', '  '.join(f'{a}={sum(rate(P[k][a]) for k in ks if P[k][a]) / max(1, sum(1 for k in ks if P[k][a])):.2f}' for a in arms_of('F2')))
