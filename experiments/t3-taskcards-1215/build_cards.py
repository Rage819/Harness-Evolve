"""Task cards part A: one causal card per TRAIN|DIAG task (65). Joins
  query      : task user_scenario (reason / known info / instructions), required documents      (per-task file; test never loaded)
  gold       : gold write sequence + CODE order dependencies computed in the sandbox (run/order_deps.json)
  harness    : pass rate per harness pool / v9 round (run/runs_inventory.json)
  trace->Y   : census labels per failed h0 run (t3-causal-1214 mech_*.json), first-divergence family (mech_runs.json),
               decision + governing clause (census text)
  order-violation check (observational + sandbox): in every recorded run, did the agent successfully execute X before Y where the
               sandbox says X breaks Y, and did Y then fail / never succeed?  -> per-task counts and pass rates.
-> run/cards.json"""
import json, re, collections, os
X = os.path.dirname(os.path.abspath(__file__)); C = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214'
TD = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks'
SP = json.load(open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/tau3-split/split.json'))
SPLIT = {t: 'evolution' for t in SP['evolution']}; SPLIT.update({t: 'diagnostic' for t in SP['diagnostic']})
DEP = json.load(open(X + '/run/order_deps.json')); INV = json.load(open(X + '/run/runs_inventory.json'))
MECH = {}
for f in ('mech_0.json', 'mech_1.json', 'mech_2.json', 'mech_3.json', 'mech_known.json'): MECH.update(json.load(open(f'{C}/{f}')))
MR = collections.defaultdict(list)
for r in json.load(open(C + '/mech_runs.json')): MR[r['tid']].append(r)
def inner(tc):
    n, a = tc.get('name'), tc.get('arguments') or {}
    if isinstance(a, str):
        try: a = json.loads(a)
        except Exception: a = {}
    if n == 'call_discoverable_agent_tool': return str(a.get('agent_tool_name'))
    if n == 'call_discoverable_user_tool': return str(a.get('discoverable_tool_name'))
    return n
def write_log(trial):
    """ordered (tool, ok) of every tool call in the run (agent and user side)."""
    try: d = json.load(open(trial + '/agent/tau2_simulation.json'))
    except Exception: return None
    res = {m.get('id'): str(m.get('content')) for m in d['messages'] if m['role'] == 'tool'}
    out = []
    for m in d['messages']:
        for tc in m.get('tool_calls') or []:
            r = res.get(tc.get('id'), '')
            out.append((inner(tc), not (r.strip().startswith('Error') or 'Error:' in r[:200])))
    return out
cards = {}
for tid in sorted(SPLIT):
    t = json.load(open(f'{TD}/{tid}.json')); us = t.get('user_scenario', {}).get('instructions', '')
    dep = DEP.get(tid, {}); neg = {(d['X'], d['Y']) for d in dep.get('neg', [])}
    runs = [r for r in INV if r['tid'] == tid]
    harness = collections.defaultdict(lambda: [0, 0])
    viol = []; 
    for r in runs:
        harness[r['pool']][0] += 1; harness[r['pool']][1] += (r['reward'] or 0) >= 1
        if neg:
            wl = write_log(r['trial']) or []
            hit = None
            for (x, y) in neg:
                ix = next((k for k, (n, ok) in enumerate(wl) if n == x and ok), None)
                if ix is None: continue
                y_before = any(n == y and ok for n, ok in wl[:ix])
                y_after_ok = any(n == y and ok for n, ok in wl[ix + 1:])
                if not y_before and not y_after_ok: hit = (x, y); break
            viol.append(dict(pool=r['pool'], passed=(r['reward'] or 0) >= 1, violation=hit))
    m = MECH.get(tid, {})
    labels = collections.Counter(x.get('label') for x in m.get('runs', []))
    cards[tid] = dict(
        tid=tid, split=SPLIT[tid],
        query=dict(scenario=us if isinstance(us, str) else json.dumps(us), required_documents=t.get('required_documents')),
        gold=dict(writes=dep.get('writes'), base_ok=dep.get('base_ok'), order_neg=dep.get('neg', []), order_pos=dep.get('pos', []), sandbox_error=dep.get('error')),
        harness={p: dict(n=n, passed=k) for p, (n, k) in sorted(harness.items())},
        failures=dict(labels=dict(labels), first_divergence=dict(collections.Counter(r['fam'] for r in MR.get(tid, []))),
                      decision=m.get('decision'), governing=m.get('governing'), note=m.get('task_note')),
        order_violation=dict(n_runs=len(viol), n_viol=sum(v['violation'] is not None for v in viol),
                             pass_if_viol=sum(v['passed'] for v in viol if v['violation']), pass_if_not=sum(v['passed'] for v in viol if not v['violation']),
                             n_not=sum(v['violation'] is None for v in viol)) if neg else None)
json.dump(cards, open(X + '/run/cards.json', 'w'), indent=1, ensure_ascii=False)
print('cards', len(cards))
