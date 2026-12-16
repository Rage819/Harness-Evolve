"""Action decisions (do / don't), τ³ train (all v9 rounds) + diag h0. Gold from tasks.json, read/write from ToolType.
For each run: required writes never made (MISSING) and writes not in gold (EXTRA); for each, the agent-side context."""
import json, glob, gzip, re, collections, sys
sys.path.insert(0, '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214')
B = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench'
D = B + '/data/tau2/domains/banking_knowledge'
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
_ws = open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/causal-evolve-v9/bench_t3.py').read()
_OKIDS = set(re.findall(r'"(task_\d+)"', _ws[_ws.index('TRAIN = ['):_ws.index(']', _ws.index('TRAIN = ['))])) | set(re.findall(r'task_\d+', open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/tau3-split/diagnostic_tasks.txt').read()))
TASKS = {i: json.load(open(f'{D}/tasks/{i}.json')) for i in sorted(_OKIDS)}  # TRAIN|DIAG whitelist
TT = {}
for f in glob.glob(B + '/src/tau2/domains/banking_knowledge/*.py'):
    for m in re.finditer(r'@is_tool\(ToolType\.(\w+)\)\s*\n\s*def (\w+)', open(f).read()): TT[m.group(2)] = m.group(1)
def unwrap(n, a):
    if n == 'call_discoverable_agent_tool': return a.get('agent_tool_name', ''), True
    return n, False
def is_write(n, disc): return (not n.startswith('get_')) if disc else TT.get(n) in ('WRITE',) or n == 'transfer_to_human_agents'
def gold_writes(tid):
    out = collections.Counter()
    for a in TASKS[tid]['evaluation_criteria'].get('actions') or []:
        if a.get('requestor', 'assistant') != 'assistant': continue
        n, disc = unwrap(a['name'], a.get('arguments') or {})
        if is_write(n, disc) and n != 'log_verification': out[n] += 1
    return out
BLOCK = re.compile(r"\b(unable to|can(?:no|')t|not (?:able|eligible|possible|permitted|allowed)|ineligible|outside (?:my|our) (?:scope|ability)|need(?:s)? to be (?:handled|reviewed)|escalat|human agent|specialist|transfer you)\b", re.I)
paths = []
for f in sorted(glob.glob(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_0*/graphs.jsonl.gz')):
    for l in gzip.open(f, 'rt'): paths.append(('train', json.loads(l)['trial_dir'] + '/agent/tau2_simulation.json'))
for pool in ('E1v2-h0-diag', 'orion-consist-E1v2h0'):
    paths += [('diag', p) for p in glob.glob(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{pool}/*/task_*/agent/tau2_simulation.json')]
MISS, EXTRA = [], []
nruns = 0
for split, p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in TASKS or not d.get('reward_info'): continue
    nruns += 1
    G = gold_writes(tid); made = collections.Counter(); seq = []; user_txt = ''; agent_txt = ''
    transfer_at = None; first_block = None
    for i, m in enumerate(d['messages']):
        if m['role'] == 'user': user_txt += ' ' + (m.get('content') or '')
        if m['role'] == 'assistant':
            c = m.get('content') or ''
            agent_txt += ' ' + c
            if first_block is None and BLOCK.search(c): first_block = i
        for tc in (m.get('tool_calls') or []) if m['role'] == 'assistant' else []:
            n, disc = unwrap(tc['name'], tc.get('arguments') or {})
            if is_write(n, disc) and n != 'log_verification':
                made[n] += 1; seq.append((i, n))
                if n == 'transfer_to_human_agents' and transfer_at is None: transfer_at = i
    ok = (d['reward_info'].get('reward') or 0) >= 1
    term = d.get('termination_reason')
    n_msgs = len(d['messages'])
    for n, k in G.items():
        if made[n] == 0:
            if term == 'max_steps': why = 'a ran out of steps'
            elif transfer_at is not None: why = 'b transferred to human first'
            elif first_block is not None: why = 'c agent declared a blocker, then stopped'
            else: why = 'd conversation ended, never attempted'
            MISS.append(dict(tid=tid, split=split, tool=re.sub(r'_\d+$', '', n), why=why, ok=ok))
    for i, n in seq:
        if n not in G:
            b = re.sub(r'_\d+$', '', n)
            asked = bool(re.search(b.replace('_', '.{0,3}').split('.{0,3}')[0], user_txt, re.I))
            EXTRA.append(dict(tid=tid, split=split, tool=b, ok=ok,
                              blocker_before=(first_block is not None and first_block < i), max_steps=term == 'max_steps'))
print('runs', nruns)
print('\nMISSING required writes:', len(MISS), 'in', len({m["tid"] for m in MISS}), 'tasks')
print('  by reason:', dict(collections.Counter(m['why'] for m in MISS).most_common()))
c = collections.Counter(m['tool'] for m in MISS)
for t, v in c.most_common(8):
    print(f'   {v:4d} {t:40s}', dict(collections.Counter(m['why'][0] for m in MISS if m['tool'] == t)), 'tasks', len({m['tid'] for m in MISS if m['tool'] == t}))
print('\nEXTRA writes:', len(EXTRA), 'in', len({m["tid"] for m in EXTRA}), 'tasks')
c = collections.Counter(m['tool'] for m in EXTRA)
for t, v in c.most_common(10):
    xs = [m for m in EXTRA if m['tool'] == t]
    print(f'   {v:4d} {t:40s} tasks {len({m["tid"] for m in xs}):2d}  blocker-declared-before {sum(m["blocker_before"] for m in xs)}  in-passing-runs {sum(m["ok"] for m in xs)}')
json.dump({'miss': MISS, 'extra': EXTRA}, open(HE + '/experiments/t3-causal-1214/action_census.json', 'w'))
