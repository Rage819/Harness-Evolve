"""Per rollout: where does the agent's decision chain for order_debit_card diverge from the environment mechanism?
Runs: t3_v9 train (all rounds) + diag h0 pools (E1v2-h0-diag, orion-consist-E1v2h0). Train/diag only."""
import json, glob, gzip, re, collections, sys
sys.path.insert(0, '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214')
import mech_debit as M
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
_ws = open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/causal-evolve-v9/bench_t3.py').read()
_OKIDS = set(re.findall(r'"(task_\d+)"', _ws[_ws.index('TRAIN = ['):_ws.index(']', _ws.index('TRAIN = ['))])) | set(re.findall(r'task_\d+', open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/tau3-split/diagnostic_tasks.txt').read()))
TASKS = {i: json.load(open(f'{M.B}/tasks/{i}.json')) for i in sorted(_OKIDS)}  # TRAIN|DIAG whitelist
TIERS = ('ENTRY', 'MID', 'PREMIUM', 'ELITE')
paths = []
for f in sorted(glob.glob(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_0*/graphs.jsonl.gz')):
    for l in gzip.open(f, 'rt'): paths.append(json.loads(l)['trial_dir'] + '/agent/tau2_simulation.json')
for pool in ('E1v2-h0-diag', 'orion-consist-E1v2h0'):
    paths += glob.glob(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{pool}/*/task_*/agent/tau2_simulation.json')
def gold_orders(tid):
    out = {}
    for a in TASKS[tid]['evaluation_criteria'].get('actions') or []:
        if a['name'] == 'call_discoverable_agent_tool' and a['arguments'].get('agent_tool_name', '').startswith('order_debit_card'):
            g = json.loads(a['arguments']['arguments']); out[g['account_id']] = g
    return out
rows = []
_BASE = None
for p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id'); 
    if tid not in TASKS: continue
    G = gold_orders(tid)
    if not G: continue
    _db = json.load(open(M.B + '/db.json'))['accounts']; accts = {**_db.get('data', _db), **M.task_accounts(tid)}
    kb = ''; said = ''; pend = {}
    for m in d['messages']:
        if m['role'] == 'tool' and pend.get(m.get('id')) == 'kb': kb += '\n' + (m.get('content') or '')
        if m['role'] == 'assistant': said += '\n' + (m.get('content') or '') + '\n' + str(m.get('reasoning_content') or '')
        for tc in m.get('tool_calls') or []:
            pend[tc['id']] = 'kb' if tc['name'] == 'KB_search' else 'db'
            if tc['name'] != 'call_discoverable_agent_tool' or not str(tc['arguments'].get('agent_tool_name', '')).startswith('order_debit_card'): continue
            try: a = json.loads(tc['arguments'].get('arguments') or '{}')
            except Exception: continue
            g = G.get(a.get('account_id'))
            if not g: rows.append(dict(tid=tid, cls='wrong account (no gold order)')); continue
            lvl = accts.get(g['account_id'], {}).get('level'); tier = next(iter(M.TIER_OF.get(lvl, {None})))
            I_map = bool(re.search(rf'{tier} TIER \([^)]*{re.escape(lvl)}', kb)) if lvl and tier else False
            I_fee = 'Replacement Limits and Shipping Fees by Tier' in kb
            low = said.lower(); ment = {t for t in TIERS if f'{t.lower()} tier' in low or f'{t.lower()}-tier' in low}
            belief = 'right' if tier in ment and len(ment) == 1 else ('wrong' if ment and tier not in ment else ('mixed' if ment else 'unstated'))
            fields = ('delivery_option', 'delivery_fee', 'card_design', 'design_fee')
            norm = lambda v: str(v).strip().upper().replace('.0', '')
            bad = [k for k in fields if norm(a.get(k)) != norm(g.get(k))]
            if not bad: cls = 'correct'
            elif not I_fee: cls = '1 retrieval: fee table never retrieved'
            elif not I_map: cls = '2 retrieval: level->tier mapping not retrieved'
            elif belief == 'wrong': cls = '3 applicability: stated wrong tier'
            else:
                f_ok = M.DELIV.get(tier, {}).get(norm(a.get('delivery_option'))) == (int(float(a.get('delivery_fee'))) if str(a.get('delivery_fee')).replace('.', '', 1).isdigit() else None)
                d_ok = M.DESIGN.get(tier, {}).get(norm(a.get('card_design'))) == (int(float(a.get('design_fee'))) if str(a.get('design_fee')).replace('.', '', 1).isdigit() else None)
                if not (f_ok and d_ok): cls = '4 derivation: fee inconsistent with tier table'
                else: cls = '5 constraint: fees right for chosen option, but option/design not the one the customer wanted'
            rows.append(dict(tid=tid, cls=cls, bad=bad, I_map=I_map, I_fee=I_fee, belief=belief, tier=tier, a={k: a.get(k) for k in fields}, g={k: g.get(k) for k in fields}))
print('order_debit_card writes:', len(rows), 'tasks', len({r['tid'] for r in rows}))
for k, v in sorted(collections.Counter(r['cls'] for r in rows).items()): print(f'  {v:4d}  {k}')
print('\ninfo present vs correctness (writes with a gold order):')
for key in ('I_fee', 'I_map'):
    for val in (True, False):
        xs = [r for r in rows if 'I_map' in r and r[key] == val]
        if xs: print(f'  {key}={val}: {sum(r["cls"] == "correct" for r in xs)}/{len(xs)} correct')
xs = [r for r in rows if 'I_map' in r and r['I_map'] and r['I_fee']]
print('  both present, by stated tier:', {b: f"{sum(r['cls']=='correct' for r in xs if r['belief']==b)}/{sum(1 for r in xs if r['belief']==b)}" for b in ('right', 'wrong', 'mixed', 'unstated')})
print('\nexamples of errors:')
for r in [r for r in rows if r['cls'] not in ('correct',) and 'a' in r][:14]: print(' ', r['tid'], r['cls'][:14], 'tier', r['tier'], 'belief', r['belief'], 'agent', r['a'], 'gold', r['g'])
