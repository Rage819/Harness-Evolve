"""Smoke assertions (t3-present075; adapted from t3-present-1214) over one run_eval jobs dir. Exit 1 on any failure."""
import json, sys, glob, os
RT = os.path.abspath(os.path.join(os.path.dirname(__file__), 'rt'))
jobs = sys.argv[1]; bad = []; n = 0; arms = {}
for t in sorted(glob.glob(f'{jobs}/*/task_*__*/')):
    n += 1; ag = t + 'agent/'
    try: meta = json.load(open(ag + 'bridge_meta.json'))
    except Exception as e: bad.append((t, 'no bridge_meta', repr(e))); continue
    if not os.path.exists(ag + 'nexau_in_memory_tracer.cleaned.json'): bad.append((t, 'no cleaned trace'))
    pr = meta.get('present')
    if not pr: bad.append((t, 'trigger never fired')); continue
    arms[pr.get('arm')] = arms.get(pr.get('arm'), 0) + 1
    if pr.get('unassigned'): bad.append((t, 'unassigned key', pr.get('key')))
    if not str(pr.get('module', '')).startswith(RT) or not str(pr.get('bridge', '')).startswith(RT): bad.append((t, 'module path', pr.get('module'), pr.get('bridge')))
    sim = json.load(open(ag + 'tau2_simulation.json'))
    sent = [m.get('content') or '' for m in sim['messages'] if m['role'] == 'assistant' and m.get('content')]
    if pr['arm'] == 'A0':
        if pr['draft'].strip() not in [x.strip() for x in sent]: bad.append((t, 'A0 draft not sent'))
        continue
    if not pr.get('note') or len(pr['note']) < 200: bad.append((t, 'empty note'))
    if pr.get('f_error'): bad.append((t, 'f_error', pr['f_error']))
    if pr.get('draft_is_last') is not True: bad.append((t, 'draft_is_last', pr.get('draft_is_last')))
    if pr['draft'].strip() in [x.strip() for x in sent]: bad.append((t, 'draft reached the customer'))
    if pr['arm'] == 'F' and 'Green Fee-Free Account: Rho out-of-network ATM fee $0.00' not in pr['note']: bad.append((t, 'F fact sheet missing'))
    if pr['arm'] == 'B' and 'out-of-network' in pr['note']: bad.append((t, 'B note carries facts'))
    tr = json.dumps(json.load(open(ag + 'nexau_in_memory_tracer.cleaned.json')))
    log = open(ag + 'nexau.txt').read()
    if 'rewrite: draft_is_last=True' not in log: bad.append((t, 'worker did not log rewrite'))
    leak = [x for x in sent if any(w in x.lower() for w in ('internal bank system', 'held back', 'internal_policy_check', 'system note', 'no additional details are attached'))]
    if leak: bad.append((t, 'note leaked to customer', leak[0][:120]))
print(f'trials {n}  arms {arms}  problems {len(bad)}')
for b in bad: print('  ', b)
sys.exit(1 if bad or n == 0 else 0)
