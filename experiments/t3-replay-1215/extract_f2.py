"""t3-replay: F2 decision contexts. For every h0 run (train round_00 + diag h0 pools; TRAIN|DIAG per-task files only)
find each agent write of a target dispute tool and the LLM call that emitted it; label the target fields right/wrong
against the best-matching gold action of that tool. Output run/contexts_f2.jsonl (one row per write decision):
  trial, tid, call_idx, tool, args, gold_args, fields {field: {agent, gold, ok}}, first_wrong_in_run (bool)
Target fields (12-14): debit customer_max_liability_amount, debit provisional_credit_eligible,
credit eligible_for_provisional_credit. $0, system python."""
import json, glob, gzip, re, collections, io, contextlib, runpy, os
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'; C14 = HE + '/experiments/t3-causal-1214'
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(C14 + '/failure_census.py')
T, gold, unpack, norm = g['T'], g['gold'], g['unpack'], g['norm']
TARGET = {'file_debit_card_transaction_dispute': ['customer_max_liability_amount', 'provisional_credit_eligible'],
          'file_credit_card_transaction_dispute': ['eligible_for_provisional_credit']}
base = lambda n: re.sub(r'_\d+$', '', str(n))
trials = [os.path.dirname(os.path.dirname(json.loads(l)['trial_dir'] + '/agent/x')) for l in gzip.open(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_00/graphs.jsonl.gz', 'rt')]
trials = [json.loads(l)['trial_dir'] for l in gzip.open(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_00/graphs.jsonl.gz', 'rt')]
for pool in ('E1v2-h0-diag', 'orion-consist-E1v2h0'):
    trials += [os.path.dirname(os.path.dirname(p)) for p in glob.glob(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{pool}/*/task_*/agent/tau2_simulation.json')]
def llm_calls(d):
    t = json.load(open(d + '/agent/nexau_in_memory_tracer.json')); L = []
    def f(n):
        if n['type'] == 'LLM': L.append(n)
        for c in n.get('children') or []: f(c)
    for n in t: f(n)
    return sorted(L, key=lambda n: n['start_time'])
out = open(os.path.dirname(os.path.abspath(__file__)) + '/run/contexts_f2.jsonl', 'w'); S = collections.Counter()
for d in trials:
    try: sim = json.load(open(d + '/agent/tau2_simulation.json'))
    except Exception: continue
    tid = sim.get('task_id')
    if tid not in T: continue
    G = gold(tid)
    if not any(base(a['tool']) in TARGET for a in G): continue
    try: L = llm_calls(d)
    except Exception: S['no tracer'] += 1; continue
    reward = (sim.get('reward_info') or {}).get('reward')
    first_wrong_seen = False; used = set()
    for ci, c in enumerate(L):
        for tc in (c['outputs'].get('tool_calls') or []):
            try: a = json.loads(tc['function']['arguments'] or '{}')
            except Exception: continue
            n, x = unpack(tc['function']['name'], a)
            if base(n) not in TARGET: continue
            cands = [(i, gg) for i, gg in enumerate(G) if gg['tool'] == n and i not in used]
            if not cands: S['write without remaining gold'] += 1; continue
            i, gg = max(cands, key=lambda p: sum(x.get(k) == v for k, v in p[1]['args'].items()))
            used.add(i)
            fields = {f: dict(agent=x.get(f), gold=gg['args'].get(f), ok=x.get(f) == gg['args'].get(f)) for f in TARGET[base(n)] if f in gg['args']}
            wrong = any(not v['ok'] for v in fields.values())
            row = dict(trial=d, tid=tid, call_idx=ci, tool=n, args=x, gold_args=gg['args'], fields=fields, reward=reward,
                       first_wrong_in_run=wrong and not first_wrong_seen)
            first_wrong_seen |= wrong
            out.write(json.dumps(row) + '\n'); S['decisions'] += 1; S['wrong' if wrong else 'right'] += 1
            for f, v in fields.items(): S[f'{base(n)}.{f} {"ok" if v["ok"] else "WRONG"}'] += 1
out.close()
for k, v in sorted(S.items()): print(f'{v:4d} {k}')
