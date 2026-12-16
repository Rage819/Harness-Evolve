"""Contrast mining: is the agent's first wrong decision one that is RIGHT in another task?
For each failed run (train v9 all rounds + diag h0), take the first divergence (failure_census rules):
  EXTRA tool X           -> contrast if X is a required agent action in some other task
  VALUE (tool, key) = v  -> contrast if v is the gold value of (tool, key) in some other task's gold action
Learnable-from-train = the 'right elsewhere' task is a TRAIN task (memory would be built from train).
Also: how many distinct contrast pairs, and the condition variables are NOT inferred here (next step). $0."""
import json, re, collections, runpy, io, contextlib, os
X = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(X + '/failure_census.py')
T, gold, unpack, keep, match, paths = g['T'], g['gold'], g['unpack'], g['keep'], g['match'], g['paths']
src = open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/causal-evolve-v9/bench_t3.py').read()
TRAIN = set(re.findall(r'"(task_\d+)"', src[src.index('TRAIN = ['):src.index(']', src.index('TRAIN = ['))]))
base = lambda n: re.sub(r'_\d+$', '', n)
# index: where is each (tool) required, and each (tool,key)=value gold
REQ = collections.defaultdict(set); VAL = collections.defaultdict(set)
for tid in T:
    for a in gold(tid):
        if a['role'] != 'a': continue
        REQ[a['tool']].add(tid)
        for k, v in a['args'].items():
            if isinstance(v, (str, bool, int, float)) or v is None: VAL[(a['tool'], k, json.dumps(v))].add(tid)
def first_event(d, tid):
    G = gold(tid); rem = list(G)
    for m in d['messages']:
        if m['role'] not in ('assistant', 'user'): continue
        for tc in m.get('tool_calls') or []:
            if tc['name'] == 'transfer_to_human_agents': continue
            n, x = unpack(tc['name'], tc.get('arguments'))
            if not keep(n): continue
            r = m['role'][0]
            j = next((k for k, gg in enumerate(rem) if gg['role'] == r and match(gg, n, x)), None)
            if j is not None: rem.pop(j); continue
            if r != 'a' or any(gg['role'] == r and match(gg, n, x) for gg in G): continue
            cands = [gg for gg in rem if gg['tool'] == n] or [gg for gg in G if gg['tool'] == n]
            if not cands: return ('EXTRA', n, None)
            best = max(cands, key=lambda gg: sum(x.get(k) == v for k, v in gg['args'].items()))
            diffs = [(k, json.dumps(x.get(k)), json.dumps(v)) for k, v in best['args'].items() if x.get(k) != v]
            return ('VALUE', n, diffs)
    return None
C = collections.Counter(); PAIRS = collections.defaultdict(lambda: collections.Counter()); nf = 0
for split, p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in T or not d.get('reward_info') or (d['reward_info'].get('reward') or 0) >= 1: continue
    nf += 1
    e = first_event(d, tid)
    if e is None: C['no wrong write (missing/other)'] += 1; continue
    kind, n, diffs = e
    if kind == 'EXTRA':
        else_ = REQ[n] - {tid}
        lab = 'EXTRA: ' + ('right in a TRAIN task' if else_ & TRAIN else 'right only in diag/test-free other task' if else_ else 'never required anywhere')
        C[lab] += 1
        if else_: PAIRS[('EXTRA', base(n))][tid] += 1
        continue
    hits = [(k, v) for k, v, gv in diffs if (VAL[(n, k, v)] - {tid})]
    tr = [(k, v) for k, v, gv in diffs if (VAL[(n, k, v)] - {tid}) & TRAIN]
    if not diffs: C['VALUE: no differing key (count/other)'] += 1
    elif tr: C['VALUE: wrong value is RIGHT in a TRAIN task'] += 1
    elif hits: C['VALUE: wrong value right only in another diag task'] += 1
    else: C['VALUE: wrong value never right anywhere (instance-specific)'] += 1
    for k, v in (tr or hits): PAIRS[('VALUE', base(n), k)][tid] += 1
print(f'failed runs {nf}')
for k, v in sorted(C.items(), key=lambda x: -x[1]): print(f'  {v:4d} ({v/nf:4.0%})  {k}')
print(f'\ndistinct contrast decision points: {len(PAIRS)}')
for k, c in sorted(PAIRS.items(), key=lambda x: -sum(x[1].values()))[:15]:
    print(f'  {sum(c.values()):4d} runs / {len(c):2d} tasks  {k}')
