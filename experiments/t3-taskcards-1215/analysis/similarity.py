"""Part C: similarity between (query Q, execution record h up to the decision point, pending action a~) and memory entries m.
(revised after REVIEW.md; see PREREG §C)
Runs: h0 runs WITH a decision point (first state-changing call; for customer-side writes the record stops before the agent's last
message preceding that call). Eligibility (leave-task-out): entry visible to task t iff its source tasks minus {t} is non-empty
(sensitivity: minus t's template family).
Similarity functions (pre-specified; decisions use S_Q, S_QH only):
  S_Q        BM25(Q, entry text)
  S_QH       BM25(Q + record text + tool names + retrieved doc ids, entry text)
  S_QH_text  BM25(Q + record text only)                                    [secondary]
  S_struct_h / S_struct_a  key overlap (tools, doc ids [, a~])             [descriptive upper reference only: shares keys with APP]
Ground truth: APP(t,m): code -> both tools in t's gold writes; policy -> trigger tool in gold writes AND doc id in required docs.
  NEED(r,m): APP and run r failed with a census first-divergence tool equal to m's trigger tool / also_needs (tool must be non-empty).
  *_within_tool: candidates restricted to entries sharing the trigger tool of a relevant entry.
Metrics: per run AUC (ties .5) and hit@3 (expected value under random tie-breaking); per task mean over its runs; reported = mean over
tasks; 90% CI by bootstrap over tasks (and runs within task), 4000 draws, seed 1215. Random hit@3 = hypergeometric. -> run/similarity.txt"""
import json, re, math, os, random, collections, sys
X = os.environ.get('TC_DIR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TR = [r for r in json.load(open(X + '/run/traces.json')) if r['d_tool']]
CARDS = json.load(open(X + '/run/cards.json'))
MEM = json.load(open(X + '/run/mem_code.json')) + [m for m in json.load(open(X + '/run/mem_policy.json')) if m.get('_valid')]
MEM = [m for m in MEM if isinstance(m.get('E'), dict) and isinstance(m.get('trigger'), dict) and m['trigger'].get('tool')]
for m in MEM:   # format coercion only: a plain-string D / scope becomes {'statement'|'applies_when': text}
    m.setdefault('D', {}); m.setdefault('scope', {}); m['source_tasks'] = sorted(set(m['source_tasks']))
    if not isinstance(m['D'], dict): m['D'] = {'statement': str(m['D'])}
    if not isinstance(m['scope'], dict): m['scope'] = {'applies_when': str(m['scope'])}
tok = lambda s: re.findall(r'[a-z0-9]+', str(s).lower())
def etext(m): return ' '.join(str(x or '') for x in [m['E'].get('statement'), m['D'].get('statement'), m['trigger'].get('cue'), m['trigger'].get('tool'),
                                                    m['trigger'].get('also_needs'), m['scope'].get('applies_when')])
DOCS = [tok(etext(m)) for m in MEM]; N = len(DOCS); avg = sum(map(len, DOCS)) / max(1, N)
DF = collections.Counter(w for d in DOCS for w in set(d)); TF = [collections.Counter(d) for d in DOCS]
def bm25(q, i, k1=1.2, b=0.75):
    s = 0.0; L = len(DOCS[i]); qs = set(q)
    for w in qs:
        if w not in TF[i]: continue
        idf = math.log(1 + (N - DF[w] + .5) / (DF[w] + .5)); f = TF[i][w]
        s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * L / avg))
    return s
def keys(m): return {k for k in (m['trigger'].get('tool'), m['trigger'].get('also_needs'), m['E'].get('doc_id')) if k}
def app(tid, m):
    g = set(CARDS[tid]['gold']['writes'] or []); req = set(CARDS[tid]['query']['required_documents'] or [])
    if m['kind'] == 'code': return m['trigger']['tool'] in g and m['trigger'].get('also_needs') in g
    return m['trigger'].get('tool') in g and m['E'].get('doc_id') in req
def need(r, m):
    if r['passed'] or not r['fam'] or not r['fam'][1] or not app(r['tid'], m): return False
    return r['fam'][1] in {x for x in (m['trigger'].get('tool'), m['trigger'].get('also_needs')) if x}
# template families (sensitivity): >= 1 shared gold write tool AND required-doc Jaccard >= .3 (mean family size 3.5, max 10)
def fam_of(t):
    g = set(CARDS[t]['gold']['writes'] or []); rq = set(CARDS[t]['query']['required_documents'] or [])
    out = {t}
    for u, c in CARDS.items():
        g2 = set(c['gold']['writes'] or []); r2 = set(c['query']['required_documents'] or [])
        if g & g2 and rq and len(rq & r2) / len(rq | r2) >= .3: out.add(u)
    return out
FAMILY = {t: fam_of(t) for t in CARDS}
def scores(r, elig):
    q = tok(r['Q']); qt = q + tok(r['text']); qh = qt + tok(' '.join(r['tools'] + r['docs']))
    obs = {str(t).split(':')[-1] for t in r['tools']} | set(r['docs'])
    return {'S_Q': [bm25(q, i) for i in elig], 'S_QH': [bm25(qh, i) for i in elig], 'S_QH_text': [bm25(qt, i) for i in elig],
            'S_struct_h': [len(keys(MEM[i]) & obs) / len(keys(MEM[i])) for i in elig],
            'S_struct_a': [len(keys(MEM[i]) & (obs | {r['d_tool']})) / len(keys(MEM[i])) for i in elig]}
def auc(s, y):
    pos = [a for a, b in zip(s, y) if b]; neg = [a for a, b in zip(s, y) if not b]
    if not pos or not neg: return None
    return sum((p > n) + .5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
def hit3(s, y, rng):
    tot = 0.0
    for _ in range(50):
        order = sorted(range(len(s)), key=lambda i: (-s[i], rng.random())); tot += any(y[i] for i in order[:3])
    return tot / 50
def rand_hit3(n, k): return 1 - (math.comb(n - k, 3) / math.comb(n, 3) if n >= 3 else 0)
FUN = ['S_Q', 'S_QH', 'S_QH_text', 'S_struct_h', 'S_struct_a']
def run_all(excl_family):
    rng = random.Random(1215); rows = collections.defaultdict(lambda: collections.defaultdict(list)); base = collections.defaultdict(list)
    for r in TR:
        ban = FAMILY[r['tid']] if excl_family else {r['tid']}
        elig = [i for i, m in enumerate(MEM) if set(m['source_tasks']) - ban]
        if not elig: continue
        S = scores(r, elig)
        for gt, f in (('APP', lambda m: app(r['tid'], m)), ('NEED', lambda m: need(r, m))):
            y = [f(MEM[i]) for i in elig]
            if not any(y) or all(y): continue
            rt = {MEM[i]['trigger'].get('tool') for i, yy in zip(elig, y) if yy}
            w = [j for j, i in enumerate(elig) if MEM[i]['trigger'].get('tool') in rt]
            base[gt].append((r['tid'], rand_hit3(len(y), sum(y))))
            yw = [y[j] for j in w]
            if any(yw) and not all(yw): base[gt + '_within_tool'].append((r['tid'], rand_hit3(len(yw), sum(yw))))
            for k in FUN:
                rows[gt][k].append((r['tid'], auc(S[k], y), hit3(S[k], y, rng)))
                if any(yw) and not all(yw):
                    sw = [S[k][j] for j in w]; rows[gt + '_within_tool'][k].append((r['tid'], auc(sw, yw), hit3(sw, yw, rng)))
    return rows, base
def tmean(v, idx):
    by = collections.defaultdict(list)
    for t, *x in v: by[t].append(x[idx])
    return by
def boot(by, B=4000, seed=1215):
    rng = random.Random(seed); ts = sorted(by); out = []
    pt = sum(sum(by[t]) / len(by[t]) for t in ts) / len(ts)
    for _ in range(B):
        s = []
        for t in (rng.choice(ts) for _ in ts):
            xs = [rng.choice(by[t]) for _ in by[t]]; s.append(sum(xs) / len(xs))
        out.append(sum(s) / len(s))
    out.sort(); return pt, out[int(.05 * B)], out[int(.95 * B)]
def report(excl_family):
    rows, base = run_all(excl_family)
    L = [f'\n=== leave-{"family" if excl_family else "task"}-out ===']
    for gt in ('APP', 'NEED', 'APP_within_tool', 'NEED_within_tool'):
        if not rows[gt]: L.append(f'{gt}: no runs'); continue
        v0 = rows[gt]['S_Q']; bt = tmean(base[gt], 0)
        L.append(f'{gt}: runs {len(v0)}, tasks {len({t for t, *_ in v0})}; random hit@3 {sum(sum(x) / len(x) for x in bt.values()) / len(bt):.2f}')
        for k in FUN:
            a = boot(tmean(rows[gt][k], 0)); h = boot(tmean(rows[gt][k], 1))
            L.append(f'  {k:11s} AUC {a[0]:.2f} [{a[1]:.2f}, {a[2]:.2f}]   hit@3 {h[0]:.2f} [{h[1]:.2f}, {h[2]:.2f}]')
        for k1, k2 in (('S_QH', 'S_Q'), ('S_QH_text', 'S_Q'), ('S_struct_a', 'S_QH')):
            by = collections.defaultdict(list)
            for (t, a1, _), (_, a2, _) in zip(rows[gt][k1], rows[gt][k2]): by[t].append(a1 - a2)
            d = boot(by); L.append(f'  AUC {k1} - {k2}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]')
    return L
lines = [f'memory entries {len(MEM)} (code {sum(m["kind"] == "code" for m in MEM)}, policy {sum(m["kind"] == "policy" for m in MEM)}); runs with a decision point {len(TR)}',
         'template families (size>1): ' + str(sorted({tuple(sorted(f)) for f in FAMILY.values() if len(f) > 1}))]
lines += report(False) + report(True)
open(X + '/run/similarity.txt', 'w').write('\n'.join(lines)); print('\n'.join(lines))
