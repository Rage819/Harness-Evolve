"""Historical h0 runs (diag pools): does TRIG fire, at which message, before the account is opened, and what does M1
read at the trigger message and at the last recommendation before the open? Also fire rate on other tasks. $0."""
import json, glob, re, sys, collections
sys.path.insert(0, 'rt'); sys.path.insert(0, 'analysis')
import present as P, m1
R = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs'
def opened_at(ms):
    for i, m in enumerate(ms):
        for t in m.get('tool_calls') or []:
            if 'open_bank_account' in str(t.get('arguments')) and 'account_class' in str(t.get('arguments')): return i
    return None
for tid in ('task_075', 'task_057'):
    print('=====', tid)
    for p in sorted(glob.glob(f'{R}/*h0*/*/{tid}__*/agent/tau2_simulation.json')):
        d = json.load(open(p)); ms = d['messages']; o = opened_at(ms)
        ti = next((i for i, m in enumerate(ms) if m['role'] == 'assistant' and m.get('content') and not m.get('tool_calls') and P.TRIG.search(m['content'])), None)
        rec = m1.recommended(ms[ti]['content']) if ti is not None else None
        print(f"  {p.split('/')[-3]} rew {d['reward_info'].get('reward')} trigger@{ti} open@{o} M1(trigger)={rec}")
n = f = 0
for p in glob.glob(f'{R}/E1v2-h0-diag/*/task_*/agent/tau2_simulation.json'):
    if re.search(r'task_0(75|57)__', p): continue
    ms = json.load(open(p))['messages']; n += 1
    f += any(m['role'] == 'assistant' and m.get('content') and P.TRIG.search(m['content']) for m in ms)
print(f'other diag runs: trigger fires in {f}/{n}')
