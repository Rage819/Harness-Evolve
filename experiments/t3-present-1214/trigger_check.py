"""Offline check of the presentation trigger on existing runs (TRAIN|DIAG only, $0).
Trigger = first agent TEXT message matching TRIG. Reports, per task: fire rate, whether it precedes the first
order_debit_card call and the customer's first delivery choice, and whether a user_id is known by then."""
import json, re, runpy, io, contextlib, collections, sys
sys.path.insert(0, '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214')
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214/failure_census.py')
paths, unpack, T = g['paths'], g['unpack'], g['T']   # T = TRAIN|DIAG only
TRIG = re.compile(r'\b(expedited|rush)\b|\b(delivery|shipping)\s+(option|speed|method|choice)s?\b', re.I)
CHOICE = re.compile(r'\b(standard|expedited|rush)\b', re.I)
DEBIT = {t for t in T if any(a['name'] == 'call_discoverable_agent_tool' and a['arguments'].get('agent_tool_name', '').startswith('order_debit_card')
                             for a in T[t]['evaluation_criteria'].get('actions') or [])}
S = collections.defaultdict(collections.Counter)
for split, p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in T or not d.get('reward_info'): continue
    key = tid if tid in DEBIT else 'non-debit (all others)'
    msgs = d['messages']; trig = order = choice = None; uid = False; uid_at_trig = None
    for i, m in enumerate(msgs):
        if m['role'] == 'assistant':
            for tc in m.get('tool_calls') or []:
                n, x = unpack(tc['name'], tc.get('arguments'))
                if 'user_id' in x: uid = True
                if order is None and re.sub(r'_\d+$', '', n) == 'order_debit_card': order = i
            if trig is None and m.get('content') and TRIG.search(m['content']): trig = i; uid_at_trig = uid
        if m['role'] == 'user' and choice is None and m.get('content') and trig is not None and CHOICE.search(m['content']): choice = i
    c = S[key]; c['runs'] += 1
    if trig is not None:
        c['fired'] += 1; c['uid_known'] += bool(uid_at_trig)
        c['before_order'] += (order is None or trig < order)
    if order is not None: c['ordered'] += 1
for k in sorted(S, key=lambda k: (k.startswith('non'), k)):
    c = S[k]; print(f"{k:24s} runs {c['runs']:3d}  fired {c['fired']:3d}  before first order {c['before_order']:3d}  user_id known at trigger {c['uid_known']:3d}  ordered {c['ordered']:3d}")
