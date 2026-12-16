"""Candidate check 12-14: what consumes the steps in max_steps runs (h0 diag + v9 round_00 train). Per run: tool-call mix,
KB_search novelty (does each search return a doc id not seen earlier in the run), longest streak of no-new-doc searches,
repeated identical non-KB calls, and gold docs seen. TRAIN|DIAG only. $0."""
import json, glob, gzip, re, collections
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
D = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge'
_src = open(HE + '/experiments/causal-evolve-v9/bench_t3.py').read()
OK = set(re.findall(r'"(task_\d+)"', _src[_src.index('TRAIN = ['):_src.index(']', _src.index('TRAIN = ['))])) | set(re.findall(r'task_\d+', open(HE + '/experiments/tau3-split/diagnostic_tasks.txt').read()))
T = {i: json.load(open(f'{D}/tasks/{i}.json')) for i in sorted(OK)}
paths = [('train', json.loads(l)['trial_dir'] + '/agent/tau2_simulation.json') for l in gzip.open(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_00/graphs.jsonl.gz', 'rt')]
for pool in ('E1v2-h0-diag', 'orion-consist-E1v2h0'):
    paths += [('diag', p) for p in glob.glob(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{pool}/*/task_*/agent/tau2_simulation.json')]
def name(tc):
    n = tc['name']; a = tc.get('arguments') or {}
    if n.startswith(('call_discoverable', 'unlock_discoverable')): n = n.split('_')[0] + ':' + re.sub(r'_\d+$', '', str(a.get('agent_tool_name') or a.get('discoverable_tool_name')))
    return n
tot = collections.Counter(); streaks = []; nov = []; reps = []; S = []; tasks = collections.Counter(); late = collections.Counter(); gold_seen = []
for split, p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in T or d.get('termination_reason') != 'max_steps': continue
    tasks[tid] += 1
    seen = set(); calls = []; pend = {}; nnew = []; sigs = collections.Counter()
    for m in d['messages']:
        if m['role'] == 'assistant':
            for tc in m.get('tool_calls') or []:
                n = name(tc); calls.append(n); pend[tc.get('id')] = n
                sigs[(n, json.dumps(tc.get('arguments'), sort_keys=True))] += 1
        elif m['role'] == 'tool' and pend.get(m.get('id')) == 'KB_search':
            ids = set(re.findall(r'ID: (doc_\S+)', str(m.get('content'))))
            nnew.append(len(ids - seen)); seen |= ids
    c = collections.Counter(calls); tot.update(c)
    run = best = 0
    for x in nnew:
        run = run + 1 if x == 0 else 0; best = max(best, run)
    streaks.append(best); nov.append((sum(x > 0 for x in nnew), len(nnew)))
    reps.append(sum(v - 1 for v in sigs.values() if v > 1))
    last = calls[-30:]; late.update(collections.Counter(last))
    req = set(T[tid].get('required_documents') or [])
    gold_seen.append((len(req & seen), len(req)))
    nmsg = len(d['messages']); nu = sum(m['role'] == 'user' for m in d['messages'])
    S.append((split, tid, nmsg, nu, len(calls), c['KB_search'], best, reps[-1]))
n = len(S)
print(f'max_steps runs {n}  tasks {len(tasks)}  top {tasks.most_common(8)}')
print(f'per run: tool calls median {sorted(x[4] for x in S)[n//2]}, KB_search median {sorted(x[5] for x in S)[n//2]}, user turns median {sorted(x[3] for x in S)[n//2]}')
print(f'KB_search novelty: searches returning >=1 new doc {sum(a for a,b in nov)}/{sum(b for a,b in nov)}; runs with a >=5-search no-new streak {sum(s>=5 for s in streaks)}/{n}; >=10 {sum(s>=10 for s in streaks)}/{n}')
print(f'identical repeated calls (same tool+args) per run: median {sorted(reps)[n//2]}, runs with >=10 repeats {sum(r>=10 for r in reps)}/{n}')
print(f'required docs all seen {sum(a==b for a,b in gold_seen)}/{n}')
print('tool mix overall:', tot.most_common(10))
print('tool mix in last 30 calls:', late.most_common(10))
print('\nper run (split task msgs userturns calls KB streak reps):')
for x in sorted(S, key=lambda x: x[1]): print('  ', x)
