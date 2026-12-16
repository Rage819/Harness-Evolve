"""Similarity part, observation side: for every h0 run of the 65 TRAIN|DIAG tasks (v9 round_00 + 2 diag h0 pools) extract
  Q      = the customer's first text message (the query)
  trace  = everything the agent saw/did BEFORE its first state-changing call (the decision point d): KB doc ids retrieved, tools
           unlocked/called, agent+customer text
  d_tool = the tool of that first write (None if the run never writes)
  passed, census label of the run (if any). $0, deterministic. -> run/traces.json"""
import json, re, os, collections
X = os.path.dirname(os.path.abspath(__file__)); C = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214'
INV = json.load(open(X + '/run/runs_inventory.json'))
H0 = {'v9-round_00', 'E1v2-h0-diag', 'orion-consist-E1v2h0'}
NONWRITE = ('log_verification', 'unlock_discoverable_agent_tool', 'give_discoverable_user_tool', 'KB_search', 'get_', 'list_', 'transfer_to_human_agents', 'unlock_', 'call_discoverable_agent_tool:get_')
LAB = {}
for f in ('mech_0.json', 'mech_1.json', 'mech_2.json', 'mech_3.json', 'mech_known.json'):
    for tid, v in json.load(open(f'{C}/{f}')).items():
        for r in v.get('runs', []): LAB[os.path.dirname(os.path.dirname(r['sim']))] = (r['label'], r.get('secondary'))
FAM = {os.path.dirname(os.path.dirname(r['sim'])): (r['fam'], r['tool']) for r in json.load(open(C + '/mech_runs.json'))}
def inner(tc):
    n, a = tc.get('name'), tc.get('arguments') or {}
    if isinstance(a, str):
        try: a = json.loads(a)
        except Exception: a = {}
    if n == 'call_discoverable_agent_tool': return str(a.get('agent_tool_name')), a
    if n == 'call_discoverable_user_tool': return str(a.get('discoverable_tool_name')), a
    if n in ('unlock_discoverable_agent_tool',): return 'unlock:' + str(a.get('agent_tool_name')), a
    if n in ('give_discoverable_user_tool',): return 'give:' + str(a.get('discoverable_tool_name')), a
    return n, a
WRITE = set(json.load(open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-envmodel-1215/gold/sample.json'))['write_tools'])
def is_write(n): return n in WRITE   # REVIEW: the 36 state-changing tools only (noop/open_webpage/transfer etc. are not writes)
out = []
for r in INV:
    if r['pool'] not in H0: continue
    d = json.load(open(r['trial'] + '/agent/tau2_simulation.json')); msgs = d['messages']
    Q = next((m.get('content') for m in msgs if m['role'] == 'user' and m.get('content') and not m.get('tool_calls')), '') or ''
    cut, d_tool, d_side = len(msgs), None, None
    for i, m in enumerate(msgs):
        if m['role'] not in ('assistant', 'user'): continue
        hit = next((n for n, a in (inner(tc) for tc in m.get('tool_calls') or []) if is_write(n)), None)
        if hit:
            d_tool, d_side = hit, m['role']
            # REVIEW: a customer-side write follows the agent's instruction/recommendation; the agent's decision point is its last
            # message before that call, so the record stops before that agent message
            cut = i if m['role'] == 'assistant' else max([j for j in range(i) if msgs[j]['role'] == 'assistant'] or [i])
            break
    docs, tools, text = [], [], []
    for m in msgs[:cut]:
        if m['role'] in ('assistant', 'user'):
            for tc in m.get('tool_calls') or []: tools.append(inner(tc)[0])
            if m.get('content'): text.append(f"{m['role']}: {m['content']}")
        elif m['role'] == 'tool':
            docs += re.findall(r'ID: (doc_[^\s|]+)', str(m.get('content') or ''))
    n_steps = cut
    k = r['trial']
    out.append(dict(tid=r['tid'], pool=r['pool'], trial=k, passed=(r['reward'] or 0) >= 1, Q=Q, docs=sorted(set(docs)), tools=sorted(set(tools)),
                    text='\n'.join(text), d_tool=d_tool, d_side=d_side, n_steps=n_steps, label=LAB.get(k), fam=FAM.get(k)))
json.dump(out, open(X + '/run/traces.json', 'w'))
print('runs', len(out), 'tasks', len({o['tid'] for o in out}), 'labelled', sum(o['label'] is not None for o in out), 'fam', sum(o['fam'] is not None for o in out),
      'failed', sum(not o['passed'] for o in out), 'no write', sum(o['d_tool'] is None for o in out))
print(collections.Counter(o['d_tool'] for o in out).most_common(8)); print('side', collections.Counter(o['d_side'] for o in out))
