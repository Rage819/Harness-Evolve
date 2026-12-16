"""Can 'which write operations does this request need' be derived WITHOUT gold (env-SCM step usable at test time)?
Gold target per task: distinct discoverable WRITE tools in evaluation_criteria.actions (agent- or user-side).
Estimators (per run, info available at decision time = before the first transfer, else whole run):
  E_seen : write tools named in KB docs the agent itself retrieved (KB_search results)
  E_bm25@k: BM25 over the 44 tool-naming docs, query = user turns so far -> write tools named in top-k docs
Train (v9 all rounds) + diag h0 only. $0."""
import json, re, glob, gzip, re, math, collections
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
D = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge'
_src = open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/causal-evolve-v9/bench_t3.py').read()
_OKIDS = set(re.findall(r'"(task_\d+)"', _src[_src.index('TRAIN = ['):_src.index(']', _src.index('TRAIN = ['))])) | set(re.findall(r'task_\d+', open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/tau3-split/diagnostic_tasks.txt').read()))
T = {i: json.load(open(f'{D}/tasks/{i}.json')) for i in sorted(_OKIDS)}  # TRAIN|DIAG whitelist: test tasks never loaded
PAT = re.compile(r'\b([a-z]+(?:_[a-z]+)+_\d{4})\b')
docs = {f.split('/')[-1][:-5]: json.load(open(f)) for f in glob.glob(D + '/documents/*.json')}
tooldocs = {k: (d.get('title', '') + '\n' + d.get('content', '')) for k, d in docs.items() if PAT.search(d.get('content', ''))}
isw = lambda n: not n.startswith(('get_',)) and 'transfer_to_human' not in n and 'initial_transfer' not in n and 'emergency_credit_bureau' not in n
docw = {k: {t for t in PAT.findall(v) if isw(t)} for k, v in tooldocs.items()}
ALLW = set().union(*docw.values())
tok = lambda s: re.findall(r'[a-z]{3,}', s.lower())
N = len(tooldocs); TF = {k: collections.Counter(tok(v)) for k, v in tooldocs.items()}
DF = collections.Counter(w for c in TF.values() for w in c); avg = sum(sum(c.values()) for c in TF.values()) / N
def bm25(q, k):
    qs = set(tok(q)); sc = {}
    for d, c in TF.items():
        L = sum(c.values()); s = 0
        for w in qs:
            if w in c: s += math.log(1 + (N - DF[w] + .5) / (DF[w] + .5)) * c[w] * 2.2 / (c[w] + 1.2 * (.25 + .75 * L / avg))
        sc[d] = s
    return [d for d, _ in sorted(sc.items(), key=lambda x: -x[1])[:k]]
def gold(tid):
    g = set()
    for a in T[tid]['evaluation_criteria'].get('actions') or []:
        a2 = a.get('arguments') or {}
        n = a2.get('agent_tool_name') or a2.get('discoverable_tool_name') or a2.get('tool_name') if 'discoverable' in a['name'] else None
        if n and a['name'] in ('call_discoverable_agent_tool', 'call_discoverable_user_tool', 'give_discoverable_user_tool') and isw(n) and PAT.fullmatch(n): g.add(n)
    return g
paths = [json.loads(l)['trial_dir'] + '/agent/tau2_simulation.json' for f in sorted(glob.glob(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_0*/graphs.jsonl.gz')) for l in gzip.open(f, 'rt')]
for pool in ('E1v2-h0-diag', 'orion-consist-E1v2h0'):
    paths += glob.glob(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{pool}/*/task_*/agent/tau2_simulation.json')
R = collections.defaultdict(lambda: collections.defaultdict(list)); ntask = set(); nogold = 0
for p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in T or not d.get('reward_info'): continue
    G = gold(tid)
    if not G: nogold += 1; continue
    ntask.add(tid); user = ''; seen = set(); pend = {}; tr = False
    for m in d['messages']:
        if m['role'] == 'user': user += ' ' + (m.get('content') or '')
        if m['role'] == 'tool' and pend.get(m.get('id')): seen |= {t for t in PAT.findall(m.get('content') or '') if isw(t)}
        if m['role'] == 'assistant':
            for tc in m.get('tool_calls') or []:
                pend[tc['id']] = tc['name'] == 'KB_search'
                if tc['name'] == 'transfer_to_human_agents': tr = True
            if tr: break
    ests = {'E_seen (agent-retrieved docs)': seen}
    for k in (1, 3, 5): ests[f'E_bm25@{k} (user turns)'] = set().union(*(docw[x] for x in bm25(user, k)))
    ests['E_bm25@3 ∪ E_seen'] = ests['E_bm25@3 (user turns)'] | seen
    for name, E in ests.items():
        r = R[name]; r['recall'].append(len(E & G) / len(G)); r['all'].append(G <= E)
        r['precision'].append(len(E & G) / len(E) if E else 0); r['size'].append(len(E))
        r['gold_in_catalogue'].append(G <= ALLW)
print(f'runs with discoverable-write gold: {len(R[next(iter(R))]["recall"])} in {len(ntask)} tasks; runs whose gold has none: {nogold}')
print(f'catalogue: {len(tooldocs)} tool docs naming {len(ALLW)} write tools')
mean = lambda x: sum(x) / len(x)
for name, r in R.items():
    print(f"  {name:32s} recall {mean(r['recall']):.2f}  all-gold-covered {mean(r['all']):.2f}  precision {mean(r['precision']):.2f}  set size {mean(r['size']):.1f}")
print('  gold tools all named in some KB doc:', f"{mean(R[next(iter(R))]['gold_in_catalogue']):.2f}")
