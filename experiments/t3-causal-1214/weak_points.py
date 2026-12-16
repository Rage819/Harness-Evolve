"""Where does the agent REALLY get decisions wrong? Per (tool, argument) decision field: accuracy of executed calls
(agent calls, plus customer calls that follow the agent's recommendation), matched to the gold action of the same tool
with maximal argument overlap. Fields kept: gold value varies across tasks and is not an id / PII / free text.
Also action decisions: tool called when not required (extra) and required tool never called. TRAIN|DIAG only. $0."""
import json, re, collections, runpy, io, contextlib, os
X = os.path.dirname(os.path.abspath(__file__)); HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(X + '/failure_census.py')
T, gold, unpack, keep, paths = g['T'], g['gold'], g['unpack'], g['keep'], g['paths']
src = open(HE + '/experiments/causal-evolve-v9/bench_t3.py').read()
TRAIN = set(re.findall(r'"(task_\d+)"', src[src.index('TRAIN = ['):src.index(']', src.index('TRAIN = ['))]))
DIAG = set(re.findall(r'task_\d+', open(HE + '/experiments/tau3-split/diagnostic_tasks.txt').read()))
OK = TRAIN | DIAG
base = lambda n: re.sub(r'_\d+$', '', n)
IDISH = re.compile(r'(_id$|^id$|name|phone|email|address|last_4|summary|description|statement|note|reason_details|date)')
vals = collections.defaultdict(set)
for tid in OK:
    for a in gold(tid):
        for k, v in a['args'].items():
            if not IDISH.search(k) and isinstance(v, (str, bool, int, float)) and len(str(v)) < 40: vals[(base(a['tool']), k)].add(json.dumps(v))
FIELDS = {fk for fk, s in vals.items() if len(s) >= 2}
F = collections.defaultdict(lambda: dict(n=0, ok=0, tr=set(), dg=set(), wrong_tasks=collections.Counter()))
A = collections.defaultdict(lambda: dict(extra=0, extra_tasks=set(), miss=0, miss_tasks=set(), req_runs=0))
for split, p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in OK or not d.get('reward_info'): continue
    G = gold(tid); called = collections.Counter()
    for m in d['messages']:
        if m['role'] not in ('assistant', 'user'): continue
        for tc in m.get('tool_calls') or []:
            if tc['name'] == 'transfer_to_human_agents': continue
            n, x = unpack(tc['name'], tc.get('arguments'))
            if not keep(n): continue
            r = m['role'][0]; called[(r, n)] += 1
            cands = [a for a in G if a['tool'] == n and a['role'] == r]
            if not cands:
                if r == 'a': A[base(n)]['extra'] += 1; A[base(n)]['extra_tasks'].add(tid)
                continue
            best = max(cands, key=lambda a: sum(x.get(k) == v for k, v in a['args'].items()))
            for k, v in best['args'].items():
                fk = (base(n), k)
                if fk in FIELDS:
                    f = F[fk]; f['n'] += 1; f['ok'] += x.get(k) == v
                    (f['tr'] if tid in TRAIN else f['dg']).add(tid)
                    if x.get(k) != v: f['wrong_tasks'][tid] += 1
    for a in G:
        if a['role'] == 'a':
            A[base(a['tool'])]['req_runs'] += 1
            if not called[('a', a['tool'])]: A[base(a['tool'])]['miss'] += 1; A[base(a['tool'])]['miss_tasks'].add(tid)
rows = sorted(((f['n'] - f['ok'], fk, f) for fk, f in F.items() if f['n'] >= 10), key=lambda x: -x[0])
print('VALUE decision fields, ranked by number of wrong calls (n>=10):')
print(f'  {"tool.field":60s} wrong/n   acc  train-tasks diag-tasks  wrong concentrated in')
for w, fk, f in rows[:18]:
    print(f'  {fk[0][:38]+"."+fk[1][:21]:60s} {w:4d}/{f["n"]:<4d} {f["ok"]/f["n"]:.2f}   {len(f["tr"]):3d}  {len(f["dg"]):3d}   {f["wrong_tasks"].most_common(3)}')
print('\nACTION decisions (agent): extra calls (tool not in gold) and required-but-never-called (per gold action x run):')
for t, a in sorted(A.items(), key=lambda x: -(x[1]['extra'] + x[1]['miss']))[:12]:
    print(f'  {t[:45]:45s} extra {a["extra"]:4d} ({len(a["extra_tasks"])} tasks)   never-called {a["miss"]:4d}/{a["req_runs"]:<4d} ({len(a["miss_tasks"])} tasks)')
