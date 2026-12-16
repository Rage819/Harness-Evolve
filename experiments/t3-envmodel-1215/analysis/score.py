"""Score step 2 (PREREG.md §4–5). usage: python score.py  -> prints M1/M2/M3, verdict. Gold line numbers: every int found under any key
containing 'line' of a gold item; extracted: item['lines'] (+ 'line')."""
import json, os, re, math, collections
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(X + '/gold/sample.json')); SAMPLE = S['sample']
G = json.load(open(X + '/gold/gold_preconditions.json')); GD = json.load(open(X + '/gold/gold_dependencies.json'))
A = json.load(open(X + '/run/stageA.json')); B = json.load(open(X + '/run/stageB.json'))['out']
def ints(o):
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if 'line' in k.lower(): out += ints_any(v)
    return out
def ints_any(v):
    if isinstance(v, bool): return []
    if isinstance(v, int): return [v]
    if isinstance(v, str):   # REVIEW B2: expand 'a-b' ranges
        out = []
        for a, b in re.findall(r'(\d+)\s*-\s*(\d+)', v): out += list(range(int(a), int(b) + 1))
        return out + [int(x) for x in re.findall(r'\d+', re.sub(r'\d+\s*-\s*\d+', ' ', v))]
    if isinstance(v, (list, tuple)): return [i for x in v for i in ints_any(x)]
    if isinstance(v, dict): return [i for x in v.values() for i in ints_any(x)]
    return []
def wilson(k, n, z=1.645):
    if n == 0: return (None, None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0, c - h), min(1, c + h))
f3 = lambda t: 'n/a' if t[0] is None else f'{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]'
# M1
tg = te = tm = 0; per = {}; cat = collections.Counter(); catm = collections.Counter()
def maxmatch(adj, n_left):   # REVIEW S: maximum bipartite matching (augmenting paths) instead of greedy
    mt = {}
    def aug(u, seen):
        for v in adj[u]:
            if v in seen: continue
            seen.add(v)
            if v not in mt or aug(mt[v], seen): mt[v] = u; return True
        return False
    for u in range(n_left): aug(u, set())
    return {u: v for v, u in mt.items()}
def glines(g, shared):
    c = set(ints({k: v for k, v in g.items() if 'line' in k.lower() and 'err' not in k.lower()}))
    e = set(ints({k: v for k, v in g.items() if 'line' in k.lower() and 'err' in k.lower()}))
    return c | (e - shared)   # REVIEW S: an error-return line shared by several gold checks only counts via condition lines
for t in SAMPLE:
    gp = (G.get(t) or {}).get('preconditions', []); ep = ((A.get(t) or {}).get('preconditions') or [])
    errs = collections.Counter(l for g in gp for l in set(ints({k: v for k, v in g.items() if 'line' in k.lower() and 'err' in k.lower()})))
    shared = {l for l, n in errs.items() if n > 1}
    gl = [glines(g, shared) for g in gp]; el = [set(ints(e)) for e in ep]
    adj = [[ei for ei, e in enumerate(el) if any(abs(a - b) <= 2 for a in g for b in e)] for g in gl]
    mm = maxmatch(adj, len(gl)); m = len(mm)
    for gi in mm: catm[gp[gi].get('category', '?')] += 1
    for g in gp: cat[g.get('category', '?')] += 1
    tg += len(gp); te += len(ep); tm += m; per[t] = (len(gp), len(ep), m)
R1 = wilson(tm, tg)
print(f'M1 preconditions: gold {tg}, extracted {te}, matched {tm}; recall {f3(R1)}  precision {f3(wilson(tm, te))}')
for t, (g, e, m) in per.items(): print(f'   {t:48s} gold {g:2d} extr {e:2d} matched {m:2d}')
print('   recall by category:', {c: f'{catm[c]}/{cat[c]}' for c in cat})
# dependencies
def pairs(kind):
    out = set()
    for k, v in B.items():
        if isinstance(v, dict) and v.get(kind): out.add(tuple(k.split('|')))
    return out
gneg = {(d['X'], d['Y']) for d in GD.get('negative', [])}; gpos = {(d['X'], d['Y']) for d in GD.get('positive', [])}
inS = lambda p: p[0] in SAMPLE or p[1] in SAMPLE
eneg = {p for p in pairs('negative') if inS(p)}; epos = {p for p in pairs('positive') if inS(p)}
cand = {tuple(k.split('|')) for k in B}
FAM = [('close_bank_account_7392', 'open_bank_account_4821'),
       ('file_credit_card_transaction_dispute_4829', 'submit_credit_limit_increase_request_7392'), ('file_credit_card_transaction_dispute_4829', 'approve_credit_limit_increase_5847'),
       ('order_replacement_credit_card_7291', 'submit_credit_limit_increase_request_7392'), ('order_replacement_credit_card_7291', 'approve_credit_limit_increase_5847')]
fam = [p for p in FAM if p in gneg]
print(f'\nM2 family negative dependencies confirmed by gold: {len(fam)}/{len(FAM)}')
for p in FAM: print(f"   {p[0]} -> {p[1]}: gold {'yes' if p in gneg else 'no'}; extracted {'yes' if p in eneg else 'no'}; reached stage B {'yes' if p in cand else 'no'}")
m2 = sum(p in eneg for p in fam)
R3, P3 = wilson(len(gneg & eneg), len(gneg)), wilson(len(gneg & eneg), len(eneg))
print(f'\nM3 negative deps (>=1 side in sample): gold {len(gneg)}, extracted {len(eneg)}, both {len(gneg & eneg)}; recall {f3(R3)} precision {f3(P3)}')
print(f'   prefilter recall: {len(gneg & cand)}/{len(gneg)}')
print(f'   missed: {sorted(gneg - eneg)}'); print(f'   extra: {sorted(eneg - gneg)}')
FMT = {(x, 'order_debit_card_5739') for x in ('transfer_funds_between_bank_accounts_7291', 'apply_checking_account_credit_5829', 'deposit_check_3847')}
g2 = gneg - FMT; print(f'   recall without the 3 "$"-format pairs (REVIEW S): {len(g2 & eneg)}/{len(g2)}')
print(f'positive deps: gold {len(gpos)}, extracted {len(epos)}, both {len(gpos & epos)}')
r1, p1 = R1[0] or 0, (wilson(tm, te)[0] or 0); r3, p3 = R3[0] or 0, P3[0] or 0
if r1 >= .8 and p1 >= .8 and fam and m2 == len(fam) and r3 >= .7 and p3 >= .7: v = 'PASS'
elif r1 < .6 or (fam and m2 < len(fam) / 2) or r3 < .4: v = 'FAIL'
else: v = 'PARTIAL'
print('\nVERDICT:', v)
