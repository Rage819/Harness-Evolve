"""Candidate check 12-14: unwanted pay/close on diag 046/047 vs train 048 (credit-card closure eligibility gate, doc logistics_003
Step 1: disputes -> pending replacement -> account age -> balance; any fails => stop). Per h0 run: which gate checks were made
(tool called + what it returned), and whether the agent paid / closed / logged reason anyway. TRAIN|DIAG only. $0."""
import json, glob, re, gzip, collections
D = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge'
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
IDS = ['task_046', 'task_047', 'task_048']
T = {i: json.load(open(f'{D}/tasks/{i}.json')) for i in IDS}
def unpack(n, a):
    a = a or {}
    if n in ('call_discoverable_agent_tool', 'call_discoverable_user_tool'):
        n = a.get('agent_tool_name') or a.get('discoverable_tool_name') or n
        x = a.get('arguments')
        try: x = json.loads(x) if isinstance(x, str) else (x or {})
        except Exception: x = {}
        return n, x
    return n, a
def runs():
    out = []
    for pool in ('E1v2-h0-diag', 'orion-consist-E1v2h0'):
        out += [('diag:' + pool, p) for p in glob.glob(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{pool}/*/task_04[678]*/agent/tau2_simulation.json')]
    for f in sorted(glob.glob(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_00/graphs.jsonl.gz')):
        for l in gzip.open(f, 'rt'):
            p = json.loads(l)['trial_dir'] + '/agent/tau2_simulation.json'
            out.append(('train:v9r0', p))
    return sorted(set(out))
GATES = {'get_user_dispute_history': 'disp', 'get_pending_replacement_orders': 'repl', 'get_closure_reason_history': 'hist'}
WRITES = ('pay_credit_card_from_checking', 'close_credit_card_account', 'log_credit_card_closure_reason', 'apply_statement_credit', 'apply_credit_card_account_flag')
rows = []
for src, p in runs():
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in T or not d.get('reward_info'): continue
    ev = []; pend = {}
    for m in d['messages']:
        if m['role'] == 'assistant':
            for tc in m.get('tool_calls') or []:
                n, x = unpack(tc['name'], tc.get('arguments'))
                base = re.sub(r'_\d+$', '', n)
                pend[tc.get('id')] = (base, x)
        elif m['role'] == 'tool':
            base, x = pend.get(m.get('id') or m.get('tool_call_id'), (None, {}))
            if base is None: continue
            c = str(m.get('content'))[:400]
            if base in GATES:
                st = re.findall(r'"status":\s*"(\w+)"', c)
                emp = 'empty' if re.search(r'\[\]|no ', c, re.I) else 'some'
                res = 'err' if 'rror' in c[:80] else (','.join(st) or emp)
                acc = str(x.get('credit_card_account_id', ''))[-6:]
                ev.append(f"{GATES[base]}[{acc}]:{res}")
            elif base.startswith(WRITES):
                acc = str(x.get('credit_card_account_id', ''))[-6:]
                bad = '!' if 'rror' in c[:120] else ''
                ev.append(f"W:{base.split('_')[0]}_{base.split('_')[1]}[{acc}]{bad}")
    rows.append((tid, src, d['reward_info'].get('reward'), d.get('termination_reason'), ev))
for tid in IDS:
    R = [r for r in rows if r[0] == tid]
    print(f'\n===== {tid}  runs {len(R)}  pass {sum((r[2] or 0) >= 1 for r in R)}')
    for r in R: print(f'  {r[1][:22]:22s} rew {r[2]}  {str(r[3])[-10:]:10s} ', ' '.join(r[4])[:330])
