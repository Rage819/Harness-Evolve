"""First divergence per FAILED run (train v9 all rounds + diag h0). Gold = tasks.json actions (requestor-aware),
writes only (reads, unlock, KB, log_verification, transfer excluded; transfer handled as cut-off). Matching: same
(requestor, tool) and identical args (all keys; strings case/space-normalised). Categories by earliest event:
  EXTRA      agent write whose tool is not in gold at all            -> applicability (process not applicable)
  VALUE      agent write of a gold tool whose args match no remaining gold action of that tool -> value/option
  MISSING    gold action never matched; sub: cut off by transfer / max_steps / user-side / other
Also reports which tools dominate each class. $0."""
import json, re, glob, gzip, re, collections
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
D = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge'
_src = open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/causal-evolve-v9/bench_t3.py').read()
_OKIDS = set(re.findall(r'"(task_\d+)"', _src[_src.index('TRAIN = ['):_src.index(']', _src.index('TRAIN = ['))])) | set(re.findall(r'task_\d+', open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/tau3-split/diagnostic_tasks.txt').read()))
T = {i: json.load(open(f'{D}/tasks/{i}.json')) for i in sorted(_OKIDS)}  # TRAIN|DIAG whitelist: test tasks never loaded
SKIP = ('get_', 'KB_search', 'unlock_discoverable', 'log_verification', 'transfer_to_human', 'grep', 'list_', 'search')
def norm(v):
    if isinstance(v, str): return re.sub(r'\s+', ' ', v.strip().lower())
    if isinstance(v, float) and v.is_integer(): return str(int(v))
    if isinstance(v, (int, float)): return str(v)
    if isinstance(v, dict): return {k: norm(x) for k, x in v.items()}
    if isinstance(v, list): return [norm(x) for x in v]
    return v
def unpack(name, args):
    args = args or {}
    if name in ('call_discoverable_agent_tool', 'call_discoverable_user_tool'):
        n = args.get('agent_tool_name') or args.get('discoverable_tool_name') or args.get('tool_name') or name
        inner = args.get('arguments')
        try: inner = json.loads(inner) if isinstance(inner, str) else (inner or {})
        except Exception: inner = {'_raw': inner}
        return n, norm(inner)
    if name == 'give_discoverable_user_tool':
        return 'give:' + str(args.get('discoverable_tool_name') or args.get('tool_name')), {}
    return name, norm({k: v for k, v in args.items() if k not in ('summary',)})
def keep(n): return not n.startswith(SKIP)
def gold(tid):
    g = []
    for a in T[tid]['evaluation_criteria'].get('actions') or []:
        n, x = unpack(a['name'], a.get('arguments'))
        if keep(n):
            ca = a.get('compare_args')
            g.append(dict(role=a.get('requestor', 'assistant')[0], tool=n, args=x, ca=ca))
    return g
def match(g, n, x):
    if g['tool'] != n: return False
    if g['ca'] is not None and len(g['ca']) == 0: return True
    keys = g['args'].keys() if g['ca'] is None or g['tool'].startswith(('call_', 'give:')) or set(g['ca']) & {'agent_tool_name', 'arguments', 'discoverable_tool_name'} else g['ca']
    return all(x.get(k) == g['args'].get(k) for k in keys)
paths = [('train', json.loads(l)['trial_dir'] + '/agent/tau2_simulation.json') for f in sorted(glob.glob(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_0*/graphs.jsonl.gz')) for l in gzip.open(f, 'rt')]
for pool in ('E1v2-h0-diag', 'orion-consist-E1v2h0'):
    paths += [('diag', p) for p in glob.glob(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{pool}/*/task_*/agent/tau2_simulation.json')]
FIRST = collections.Counter(); ANY = collections.Counter(); TOOLS = collections.defaultdict(collections.Counter)
TASKS = collections.defaultdict(set); nfail = npass = 0; pass_any = collections.Counter()
for split, p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in T or not d.get('reward_info'): continue
    ok = (d['reward_info'].get('reward') or 0) >= 1
    G = gold(tid); rem = list(G); events = []; transfer_at = None
    for i, m in enumerate(d['messages']):
        if m['role'] not in ('assistant', 'user'): continue
        for tc in m.get('tool_calls') or []:
            if tc['name'] == 'transfer_to_human_agents' and m['role'] == 'assistant':
                transfer_at = transfer_at if transfer_at is not None else i; continue
            n, x = unpack(tc['name'], tc.get('arguments'))
            if not keep(n): continue
            r = m['role'][0]
            j = next((k for k, g in enumerate(rem) if g['role'] == r and match(g, n, x)), None)
            if j is not None: rem.pop(j); continue
            if r != 'a': continue
            if any(g['role'] == r and match(g, n, x) for g in G): continue  # repeat of an already-matched gold call
            if any(g['tool'] == n for g in G): events.append((i, 'VALUE', n))
            else: events.append((i, 'EXTRA', n))
    for g in rem:
        if g['role'] == 'u': sub = 'MISSING user-side'
        elif transfer_at is not None: sub = 'MISSING cut off by transfer'
        elif d.get('termination_reason') == 'max_steps': sub = 'MISSING ran out of steps'
        else: sub = 'MISSING other'
        events.append((10 ** 6, sub, g['tool']))
    cats = {e[1] for e in events}
    if ok:
        npass += 1
        for c in cats: pass_any[c] += 1
        continue
    nfail += 1
    if not events: FIRST['none detected'] += 1; continue
    first = min(events)
    FIRST[first[1]] += 1; TOOLS[first[1]][re.sub(r'_\d+$', '', first[2])] += 1; TASKS[first[1]].add(tid)
    for c in cats: ANY[c] += 1
print(f'failed runs {nfail}, passed runs {npass}')
print('\nFIRST divergence in failed runs:')
for c, v in FIRST.most_common(): print(f'  {v:4d} ({v/nfail:4.0%})  {c:30s} tasks {len(TASKS[c]):2d}  top tools {TOOLS[c].most_common(4)}')
print('\ncontains (failed runs) vs (passed runs, = detector false-positive rate):')
for c in sorted(set(ANY) | set(pass_any)): print(f'  {c:30s} failed {ANY[c]/nfail:4.0%}   passed {pass_any[c]/npass:4.0%}')
