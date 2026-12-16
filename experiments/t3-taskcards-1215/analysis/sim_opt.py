"""Optimise HOW the execution record is used for retrieval, driven by the C result (raw record text hurt: S_QH - S_Q < 0).
Dev/confirm by task (seed 1215, stratified by evolution/diagnostic): variants are ranked on DEV tasks only; the single best is then
compared with S_Q once on CONFIRM tasks. Same entries, eligibility (leave-task-out), ground truths and bootstrap as similarity.py.
Variants (fixed in advance):
  V0 S_Q                 query only (current best)
  V1 Q+cust              query + all customer text in the record (the customer states facts and goals)
  V2 Q+agent             query + agent text only (control: expected to hurt, as in C)
  V3 Q->cond             query matched against the entry's cue + applies_when fields only
  V4 Q+cust->cond        V1 matched against cue + applies_when only
  V5 V0 + pending action query score + 1 x (median positive S_Q) if the entry's trigger tool == the pending action a~
  V6 V4 - not_when       V4 minus 0.5 x BM25(V1 text, entry not_when)
Selection metric: NEED AUC (closest to "the entry is about this run's actual failure"), tie -> APP AUC.
Confirm: best - V0 on NEED and APP (task-mean, 90% CI). -> run/sim_opt.txt"""
import json, re, math, os, random, collections, statistics, runpy, io, contextlib
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()): S = runpy.run_path(X + '/analysis/similarity.py')
MEM, TR, tok, app, need, boot, tmean, auc = S['MEM'], S['TR'], S['tok'], S['app'], S['need'], S['boot'], S['tmean'], S['auc']
def mk(field_fn):
    D = [tok(field_fn(m)) for m in MEM]; N = len(D); avg = sum(map(len, D)) / N
    DF = collections.Counter(w for d in D for w in set(d)); TF = [collections.Counter(d) for d in D]
    def f(q, i, k1=1.2, b=.75):
        s = 0.0
        for w in set(q):
            if w in TF[i]:
                idf = math.log(1 + (N - DF[w] + .5) / (DF[w] + .5)); x = TF[i][w]; s += idf * x * (k1 + 1) / (x + k1 * (1 - b + b * len(D[i]) / avg))
        return s
    return f
full = mk(S['etext']); cond = mk(lambda m: f"{m['trigger'].get('cue', '')} {m['scope'].get('applies_when', '')}"); notw = mk(lambda m: str(m['scope'].get('not_when', '')))
def parts(r):
    cust, ag, cur = [], [], None   # REVIEW_D B1: continuation lines belong to the last speaker
    for l in r['text'].split('\n'):
        if l.startswith('user: '): cur, l = cust, l[6:]
        elif l.startswith('assistant: '): cur, l = ag, l[11:]
        if cur is not None: cur.append(l)
    return tok(r['Q']), tok(r['Q'] + ' ' + ' '.join(cust)), tok(r['Q'] + ' ' + ' '.join(ag))
def variants(r, elig):
    q, qc, qa = parts(r)
    v0 = [full(q, i) for i in elig]; pos = [x for x in v0 if x > 0]; bonus = statistics.median(pos) if pos else 1.0
    v4 = [cond(qc, i) for i in elig]
    return {'V0': v0, 'V1': [full(qc, i) for i in elig], 'V2': [full(qa, i) for i in elig], 'V3': [cond(q, i) for i in elig], 'V4': v4,
            'V5': [a + bonus * (MEM[i]['trigger'].get('tool') == r['d_tool']) for a, i in zip(v0, elig)],
            'V6': [a - .5 * notw(qc, i) for a, i in zip(v4, elig)]}
SP = json.load(open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/tau3-split/split.json'))
rng = random.Random(1215); DEV = set()
for k in ('evolution', 'diagnostic'):
    ts = sorted({r['tid'] for r in TR if r['tid'] in SP[k]}); rng.shuffle(ts); DEV |= set(ts[:len(ts) // 2])
rows = {s: collections.defaultdict(lambda: collections.defaultdict(list)) for s in ('dev', 'confirm')}
for r in TR:
    elig = [i for i, m in enumerate(MEM) if set(m['source_tasks']) - {r['tid']}]
    V = variants(r, elig); part = 'dev' if r['tid'] in DEV else 'confirm'
    for gt, f in (('APP', lambda m: app(r['tid'], m)), ('NEED', lambda m: need(r, m))):
        y = [f(MEM[i]) for i in elig]
        if not any(y) or all(y): continue
        for k, s in V.items(): rows[part][gt][k].append((r['tid'], auc(s, y)))
L = [f"dev tasks {len({t for t, _ in rows['dev']['APP']['V0']})}, confirm tasks {len({t for t, _ in rows['confirm']['APP']['V0']})}"]
for part in ('dev',):
    for gt in ('NEED', 'APP'):
        L.append(f'{part} {gt}: ' + '  '.join(f'{k} {boot(tmean(v, 0))[0]:.3f}' for k, v in sorted(rows[part][gt].items())))
pt = lambda part, gt, k: boot(tmean(rows[part][gt][k], 0))[0]
# REVIEW_D B2: V5 (pending-action gate) shares its key with NEED and uses no record -> reported, never selected
for k in sorted(rows['dev']['NEED']):
    L.append(f"dev {k} - V0: NEED {pt('dev', 'NEED', k) - pt('dev', 'NEED', 'V0'):+.3f}  APP {pt('dev', 'APP', k) - pt('dev', 'APP', 'V0'):+.3f}")
for part in ('dev', 'confirm'):
    for gt in ('NEED', 'APP'): L.append(f"{part} {gt}: runs {len(rows[part][gt]['V0'])}, tasks {len({t for t, _ in rows[part][gt]['V0']})}")
best = max([k for k in rows['dev']['NEED'] if k not in ('V0', 'V5')], key=lambda k: (round(pt('dev', 'NEED', k), 3), pt('dev', 'APP', k)))
L.append(f'selected on dev: {best} (vs V0: NEED {pt("dev", "NEED", best) - pt("dev", "NEED", "V0"):+.3f})')
for gt in ('NEED', 'APP'):
    by = collections.defaultdict(list)
    for (t, a1), (_, a0) in zip(rows['confirm'][gt][best], rows['confirm'][gt]['V0']): by[t].append(a1 - a0)
    d = boot(by); b = boot(tmean(rows['confirm'][gt][best], 0)); z = boot(tmean(rows['confirm'][gt]['V0'], 0))
    L.append(f'CONFIRM {gt}: {best} AUC {b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]  V0 {z[0]:.2f}  diff {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]')
dN = [l for l in L if l.startswith('CONFIRM NEED')][0]; lo, hi = map(float, re.findall(r'diff [+-][\d.]+ \[([+-][\d.]+), ([+-][\d.]+)\]', dN)[0])
nt = len({t for t, _ in rows['confirm']['NEED']['V0']})
L.append('VERDICT: ' + ('undecided (confirm NEED tasks < 10)' if nt < 10 else 'record use improved' if lo > 0 else 'no gain from these record uses' if hi < .02 else 'undecided'))
# also V5 on confirm, descriptive (circular with NEED)
by = collections.defaultdict(list)
for (t, a1), (_, a0) in zip(rows['confirm']['NEED']['V5'], rows['confirm']['NEED']['V0']): by[t].append(a1 - a0)
d = boot(by); L.append(f'descriptive V5 - V0 on CONFIRM NEED (circular key): {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]')
open(X + '/run/sim_opt.txt', 'w').write('\n'.join(L)); print('\n'.join(L))
