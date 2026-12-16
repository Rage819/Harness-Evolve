"""t3-memreplay analysis (PREREG.md). Pass = tau2 reward >= 1 (benchmark's own DB check). Per task pass rate per arm; PRIMARY:
MEM - RAND mean over tasks, 90% CI by bootstrap over tasks (task-level differences), 4000 draws, seed 1215.
HELPS if CI low > 0; DOES NOT HELP if CI high < .05; else UNDECIDED. Secondary: MEM - H0, RAND - H0; MEM - RAND split by whether
the delivered MEM entries contain an entry applicable to the task (APP, as t3-taskcards); delivery check from memnote.jsonl."""
import json, glob, os, random, collections, re
X = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(X + '/../t3-taskcards-1215/run/cards.json')); E = {e['id']: e for e in json.load(open(X + '/entries.json'))}
def app(t, e):
    g = set(C[t]['gold']['writes'] or []); req = set(C[t]['query']['required_documents'] or [])
    if e['kind'] == 'code': return e['about_tool'] in g and e['also'] in g
    return e['about_tool'] in g and e['doc_id'] in req
INFRA = collections.Counter(); SALV = collections.Counter(); R = collections.defaultdict(lambda: collections.defaultdict(list)); DEL = collections.defaultdict(list); NOD = collections.Counter()
for arm in ('mem', 'rand', 'h0'):
    for p in glob.glob(f'{X}/run/rows/{arm}/task_*/jobs/*/task_*/agent/tau2_simulation.json') + glob.glob(f'{X}/run/rows/{arm}/task_*/jobs_r/*/task_*/agent/tau2_simulation.json'):
        t = p.split('/rows/')[1].split('/')[1]
        if not re.fullmatch(r'task_\d+', t): continue   # REVIEW S: skip .partial-* row dirs
        try: d = json.load(open(p))
        except Exception: INFRA[arm] += 1; continue
        if not d.get('reward_info') or str(d.get('termination_reason')) in ('agent_error', 'user_error', 'infrastructure_error', 'error'):
            INFRA[arm] += 1; continue   # REVIEW S: infrastructure failures excluded and reported
        R[arm][t].append(float((d['reward_info'].get('reward') or 0) >= 1))
        if arm != 'h0':
            logs = glob.glob(os.path.dirname(os.path.dirname(p)) + '/**/memnote.jsonl', recursive=True)
            ev = [json.loads(l) for f in logs for l in open(f)]
            dl = [e for e in ev if e.get('event') == 'deliver']
            if dl and arm == 'mem': DEL[t].append(dl[0]['ids'])
            if not dl: NOD[arm] += 1
    # 12-15 reallocation: finished runs salvaged from cancelled jobs (salvaged.json; delivery from their finished traces)
    for sp in glob.glob(f'{X}/run/rows/{arm}/task_*/salvaged.json'):
        t = sp.split('/rows/')[1].split('/')[1]; S = json.load(open(sp))
        for s in S['sims']:
            if str(s.get('termination_reason')) in ('agent_error', 'user_error', 'infrastructure_error', 'error'): INFRA[arm] += 1; continue
            R[arm][t].append(float((s['reward_info'].get('reward') or 0) >= 1)); SALV[arm] += 1
        if arm != 'h0':
            for ev in S['memnote']:
                dl = [e for e in ev if e.get('event') == 'deliver']
                if dl and arm == 'mem': DEL[t].append(dl[0]['ids'])
                if not dl: NOD[arm] += 1
tasks = sorted(set(R['mem']) & set(R['rand']))
def boot(a, b, ts, B=4000, seed=1215):
    rng = random.Random(seed); m = lambda v: sum(v) / len(v)
    pt = sum(m(R[a][t]) - m(R[b][t]) for t in ts) / len(ts); out = []
    for _ in range(B):
        s = 0.0
        for t in (rng.choice(ts) for _ in ts): s += m(R[a][t]) - m(R[b][t])   # REVIEW S: bootstrap over tasks only
        out.append(s / len(ts))
    out.sort(); return pt, out[int(.05 * B)], out[int(.95 * B)]
L = [f'tasks with mem+rand {len(tasks)}; runs ' + ', '.join(f'{a} {sum(map(len, R[a].values()))}' for a in R) + f'; runs without delivery {dict(NOD)}; infrastructure failures excluded {dict(INFRA)}; salvaged runs {dict(SALV)}']
for a in ('mem', 'rand', 'h0'): L.append(f'  pass {a}: {sum(sum(v) for v in R[a].values()) / max(1, sum(map(len, R[a].values()))):.3f} (run mean)')
d = boot('mem', 'rand', tasks)
nruns = {a: sum(map(len, R[a].values())) for a in ('mem', 'rand')}
bad = any(NOD[a] > .10 * max(1, nruns[a]) for a in ('mem', 'rand'))
verdict = 'INVALID (note not delivered in > 10% of runs)' if bad else 'HELPS' if d[1] > 0 else 'DOES NOT HELP' if d[2] < .05 else 'UNDECIDED'
L.append(f'PRIMARY MEM - RAND (task mean): {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] -> {verdict}')
th = sorted(set(tasks) & set(R['h0']))
for a, b in (('mem', 'h0'), ('rand', 'h0')):
    x = boot(a, b, th); L.append(f'secondary {a.upper()} - H0 over {len(th)} tasks: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]')
hitT = [t for t in tasks if DEL[t] and sum(any(app(t, E[i]) for i in ids if i in E) for ids in DEL[t]) / len(DEL[t]) >= .5]
missT = [t for t in tasks if t not in hitT]
for name, ts in (('retrieval hit (applicable entry delivered in >= half of MEM runs)', hitT), ('retrieval miss', missT)):
    if len(ts) >= 3: x = boot('mem', 'rand', ts); L.append(f'MEM - RAND, {name}: {len(ts)} tasks {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]')
L.append('per task (mem / rand / h0 pass rate):')
for t in tasks: L.append(f'  {t}: ' + ' / '.join(f'{sum(R[a][t]) / len(R[a][t]):.2f}({len(R[a][t])})' if R[a][t] else '-' for a in ('mem', 'rand', 'h0')) + ('  HIT' if t in hitT else ''))
open(X + '/run/analysis.txt', 'w').write('\n'.join(L)); print('\n'.join(L))
