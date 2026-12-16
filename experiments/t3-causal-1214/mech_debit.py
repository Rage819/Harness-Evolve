"""Environment mechanism for order_debit_card (τ³ banking), written from policy docs; verified against gold
actions of train+diag tasks only.
  level (DB accounts.level) --doc 005/others--> tier --doc 029--> delivery_fee(option), design_fee(design)"""
import json, re, glob
B = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge'
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
TIER_OF = {}
for f in glob.glob(B + '/documents/*.json'):
    c = json.load(open(f)).get('content') or ''
    for m in re.finditer(r'(ENTRY|MID|PREMIUM|ELITE) TIER \(([^)]*(?:\([^)]*\)[^)]*)*)\)', c):
        for name in re.split(r',\s*', m.group(2)):
            name = re.sub(r'\s*\(.*?(\)|$)', '', name).strip()
            if name: TIER_OF.setdefault(name, set()).add(m.group(1))
DELIV = {'ENTRY': {'STANDARD': 0}, 'MID': {'STANDARD': 0, 'EXPEDITED': 15},
         'PREMIUM': {'STANDARD': 0, 'EXPEDITED': 0, 'RUSH': 35}, 'ELITE': {'STANDARD': 0, 'EXPEDITED': 0, 'RUSH': 0}}
NEW_ORDER = {'STANDARD': 0, 'EXPEDITED': 15, 'RUSH': 35}            # doc 023 base fees
DESIGN = {'ENTRY': {'CLASSIC': 0, 'PREMIUM': 10, 'CUSTOM': 25}, 'MID': {'CLASSIC': 0, 'PREMIUM': 10, 'CUSTOM': 25},
          'PREMIUM': {'CLASSIC': 0, 'PREMIUM': 0, 'CUSTOM': 15}, 'ELITE': {'CLASSIC': 0, 'PREMIUM': 0, 'CUSTOM': 0}}
def _find_accounts(x):
    if isinstance(x, dict):
        if 'accounts' in x and isinstance(x['accounts'], dict):
            a = x['accounts']; return a.get('data', a)
        for v in x.values():
            r = _find_accounts(v)
            if r: return r
    elif isinstance(x, list):
        for v in x:
            r = _find_accounts(v)
            if r: return r
    return None


def task_accounts(tid):
    import os
    p = f'{B}/tasks/{tid}.json'
    return (_find_accounts(json.load(open(p)).get('initial_state')) or {}) if os.path.exists(p) else {}


if __name__ == '__main__':
    db = json.load(open(B + '/db.json'))
    acc = db['accounts']['data'] if 'data' in db['accounts'] else db['accounts']
    src = open(HE + '/experiments/causal-evolve-v9/bench_t3.py').read()
    TRAIN = set(re.findall(r'"(task_\d+)"', src[src.index('TRAIN = ['):src.index(']', src.index('TRAIN = ['))]))
    DIAG = set(re.findall(r'task_\d+', open(HE + '/experiments/tau3-split/diagnostic_tasks.txt').read()))
    T = {i: json.load(open(f'{B}/tasks/{i}.json')) for i in sorted(TRAIN | DIAG)}  # per-task files, TRAIN|DIAG only
    print('tier map:', {k: sorted(v) for k, v in sorted(TIER_OF.items())})
    ok = n = 0
    for tid in sorted(TRAIN | DIAG):
        for a in T[tid]['evaluation_criteria'].get('actions') or []:
            if a['name'] != 'call_discoverable_agent_tool' or not a['arguments'].get('agent_tool_name', '').startswith('order_debit_card'): continue
            g = json.loads(a['arguments']['arguments']); n += 1
            lvl = task_accounts(tid).get(g.get('account_id'), acc.get(g.get('account_id'), {})).get('level'); tiers = TIER_OF.get(lvl, set())
            tier = next(iter(tiers)) if len(tiers) == 1 else None
            rep = g.get('reason') not in (None, 'new', 'first_card')
            pf = (DELIV.get(tier, {}).get(g['delivery_option']) if tier else None)
            pd = DESIGN.get(tier, {}).get(g['card_design']) if tier else None
            hit = pf == g['delivery_fee'] and pd == g['design_fee']; ok += hit
            print(f"{tid} acct={g.get('account_id')} level={lvl!r} tier={tier} opt={g['delivery_option']} gold_fee={g['delivery_fee']} pred={pf} "
                  f"design={g['card_design']} gold={g['design_fee']} pred={pd} {'OK' if hit else 'MISS'} keys={sorted(g)}")
    print(f'mechanism reproduces gold fees: {ok}/{n}')
