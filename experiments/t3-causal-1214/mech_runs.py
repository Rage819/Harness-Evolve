"""[mech_runs.py: copy of coverage_h0.py that also dumps per-failed-run rows to mech_runs.json]
12-14 coverage census: which share of h0 FAILED runs (train round_00 + diag h0) has its first
divergence at a node our route (deliver task-relevant facts/docs right before the agent presents a choice or writes)
could plausibly fix? Reuses failure_census first-divergence logic. Families:
  F1 choice      : wrong value at a choice decision (order_debit_card / open_bank_account / apply_for_credit_card) OR
                   customer-side gold tool called with wrong args (agent's identification/recommendation)  -> 090/075 type
  F2 write-param : wrong args on any other write (disputes, credits, ...)                                    -> pre-write facts
  F3 extra write : write not required at all (close/pay/...)                                               -> gate/applicability
  F4 out of steps: max_steps (search over-reading)                                                         -> mechanism B
  F5 process     : transfer cut-off / customer never called tool / missing other / none detected           -> outside route
Per run + per task. TRAIN|DIAG only (per-task files). $0."""
import json, glob, gzip, re, collections, io, contextlib, runpy, os
X = os.path.dirname(os.path.abspath(__file__)); HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(X + '/failure_census.py')
T, gold, unpack, keep, match = g['T'], g['gold'], g['unpack'], g['keep'], g['match']
paths = [('train', json.loads(l)['trial_dir'] + '/agent/tau2_simulation.json') for l in gzip.open(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_00/graphs.jsonl.gz', 'rt')]
for pool in ('E1v2-h0-diag', 'orion-consist-E1v2h0'):
    paths += [('diag', p) for p in glob.glob(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{pool}/*/task_*/agent/tau2_simulation.json')]
CHOICE = {'order_debit_card', 'open_bank_account', 'apply_for_credit_card'}
base = lambda n: re.sub(r'_\d+$', '', str(n))
FAM = collections.Counter(); PT = collections.defaultdict(collections.Counter); RUNS = collections.Counter(); PASS = collections.Counter()
SPLIT = {}
ROWS = []
for split, p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in T or not d.get('reward_info'): continue
    SPLIT[tid] = split; RUNS[tid] += 1
    if (d['reward_info'].get('reward') or 0) >= 1: PASS[tid] += 1; continue
    G = gold(tid); rem = list(G); events = []; transfer_at = None; user_called = set()
    for i, m in enumerate(d['messages']):
        if m['role'] not in ('assistant', 'user'): continue
        for tc in m.get('tool_calls') or []:
            if tc['name'] == 'transfer_to_human_agents' and m['role'] == 'assistant':
                transfer_at = transfer_at if transfer_at is not None else i; continue
            n, x = unpack(tc['name'], tc.get('arguments'))
            if not keep(n): continue
            r = m['role'][0]
            if r == 'u': user_called.add(base(n))
            j = next((k for k, gg in enumerate(rem) if gg['role'] == r and match(gg, n, x)), None)
            if j is not None: rem.pop(j); continue
            if r != 'a': continue
            if any(gg['role'] == r and match(gg, n, x) for gg in G): continue
            if any(gg['tool'] == n for gg in G): events.append((i, 'F1 choice' if base(n) in CHOICE else 'F2 write-param', n))
            else: events.append((i, 'F3 extra write', n))
    for gg in rem:
        if gg['role'] == 'u': sub = 'F1 choice' if base(gg['tool']) in user_called else 'F5 process'
        elif transfer_at is not None: sub = 'F5 process'
        elif d.get('termination_reason') == 'max_steps': sub = 'F4 out of steps'
        else: sub = 'F5 process'
        events.append((10 ** 6, sub, gg['tool']))
    fam = min(events)[1] if events else 'F5 process'
    ROWS.append(dict(tid=tid, split=split, sim=p, fam=fam, first=(min(events)[0] if events and min(events)[0] < 10**6 else None), tool=(min(events)[2] if events else None), term=d.get('termination_reason'), missing=[gg['tool'] for gg in rem]))
    FAM[fam] += 1; PT[tid][fam] += 1
nf = sum(FAM.values()); nr = sum(RUNS.values())
print(f'h0 runs {nr} (tasks {len(RUNS)}), failed {nf} ({nf/nr:.0%})')
for k in sorted(FAM): print(f'  {k:16s} {FAM[k]:4d} ({FAM[k]/nf:4.0%} of failures, {FAM[k]/nr:4.0%} of all runs)  tasks {sum(1 for t in PT if PT[t][k])}')
print('\nper split:')
for s in ('train', 'diag'):
    f = collections.Counter(); n = 0
    for t in RUNS:
        if SPLIT[t] == s: f.update(PT[t]); n += RUNS[t]
    print(f'  {s}: runs {n}, ' + ', '.join(f'{k.split()[0]} {f[k]/n:.0%}' for k in sorted(FAM)))
dom = collections.Counter(max(PT[t], key=PT[t].get) for t in PT if PT[t])
print('\ntasks by dominant failure family:', dict(sorted(dom.items())))
print('task table (tid split pass/runs | families):')
for t in sorted(RUNS):
    print(f'  {t} {SPLIT[t]:5s} {PASS[t]:2d}/{RUNS[t]:2d} | ' + ', '.join(f'{k.split()[0]}:{v}' for k, v in sorted(PT[t].items())))

json.dump(ROWS, open(X + '/mech_runs.json', 'w'), indent=0)
print('rows', len(ROWS))
