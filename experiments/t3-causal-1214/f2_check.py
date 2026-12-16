"""12-14 F2 check: failures whose FIRST divergence is a wrong-argument write on a non-choice tool (F2 in
coverage_h0.py). Per such write: which compared fields differ from the best-matching gold action, and was the gold value
already VISIBLE to the agent before the write (in a tool result = DB/KB output, or a customer message)?
  seen_tool   : gold value literally in an earlier tool result (DB lookup or KB doc)  -> facts present, not used (075-like)
  seen_user   : gold value only in an earlier customer message                          -> customer said it, not used
  not_seen    : gold value nowhere in context before the write                          -> missing fact or needs derivation
Also: was the agent's wrong value seen in context (copied the wrong thing)? h0 runs only, TRAIN|DIAG per-task files. $0."""
import json, glob, gzip, re, collections, io, contextlib, runpy, os
X = os.path.dirname(os.path.abspath(__file__)); HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(X + '/failure_census.py')
T, gold, unpack, keep, match, norm = g['T'], g['gold'], g['unpack'], g['keep'], g['match'], g['norm']
paths = [json.loads(l)['trial_dir'] + '/agent/tau2_simulation.json' for l in gzip.open(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_00/graphs.jsonl.gz', 'rt')]
for pool in ('E1v2-h0-diag', 'orion-consist-E1v2h0'):
    paths += glob.glob(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{pool}/*/task_*/agent/tau2_simulation.json')
CHOICE = {'order_debit_card', 'open_bank_account', 'apply_for_credit_card'}
base = lambda n: re.sub(r'_\d+$', '', str(n))
def flat(v):
    if isinstance(v, dict): return [y for x in v.values() for y in flat(x)]
    if isinstance(v, list): return [y for x in v for y in flat(x)]
    return [v]
def variants(v):
    s = str(v).lower().strip(); out = {s}
    try:
        f = float(s); out |= {f'{f:.2f}', f'{f:,.2f}', str(int(f)) if f.is_integer() else s}
    except ValueError: out |= {s.replace('_', ' '), s.replace('_', '-')}
    return {o for o in out if len(o) >= 2}
def seen(v, text): return any(o in text for o in variants(v))
FLD = collections.Counter(); KIND = collections.Counter(); WRONG_SRC = collections.Counter(); PERTASK = collections.defaultdict(collections.Counter)
EX = collections.defaultdict(list); nrun = 0; TYPE = collections.Counter(); RET = []
for p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in T or not d.get('reward_info') or (d['reward_info'].get('reward') or 0) >= 1: continue
    G = gold(tid); rem = list(G); first = None; transfer = False
    for i, m in enumerate(d['messages']):
        if m['role'] not in ('assistant', 'user'): continue
        for tc in m.get('tool_calls') or []:
            if tc['name'] == 'transfer_to_human_agents' and m['role'] == 'assistant': transfer = True; continue
            n, x = unpack(tc['name'], tc.get('arguments'))
            if not keep(n): continue
            r = m['role'][0]
            j = next((k for k, gg in enumerate(rem) if gg['role'] == r and match(gg, n, x)), None)
            if j is not None: rem.pop(j); continue
            if r != 'a' or any(gg['role'] == r and match(gg, n, x) for gg in G): continue
            if first is None: first = (i, n, x, any(gg['tool'] == n for gg in G))
        if first: break
    if not first or not first[3] or base(first[1]) in CHOICE: continue   # only F2 = wrong args on a gold, non-choice tool
    i, n, x = first[:3]; nrun += 1
    cands = [gg for gg in G if gg['tool'] == n]
    gg = max(cands, key=lambda c: sum(x.get(k) == v for k, v in c['args'].items()))
    keys = gg['ca'] if gg['ca'] else list(gg['args'])
    pend = {}; retrieved = set()
    for m in d['messages'][:i]:
        if m['role'] == 'tool' and pend.get(m.get('id')): retrieved |= set(re.findall(r'doc_[a-z_()\-]+_\d{3}', m.get('content') or ''))
        for tc in m.get('tool_calls') or []:
            if m['role'] == 'assistant': pend[tc['id']] = tc['name'] == 'KB_search'
    req = set(re.findall(r'doc_[a-z_()\-]+_\d{3}', str(T[tid].get('required_documents'))))
    RET.append(len(req & retrieved) / max(1, len(req)))
    tooltxt = ' '.join(str(m.get('content') or '') for m in d['messages'][:i] if m['role'] == 'tool').lower()
    usertxt = ' '.join(str(m.get('content') or '') for m in d['messages'][:i] if m['role'] == 'user').lower()
    for k in keys:
        gv, av = gg['args'].get(k), x.get(k)
        if gv == av: continue
        FLD[(base(n), k)] += 1
        ty = 'object id' if re.search(r'(_id|last_4)', k) else 'amount (rule-computed)' if re.search(r'amount', k) else 'judgement field (rule-derived bool/enum)'
        if k in ('new_pin', 'purchase_date'): ty = 'customer-given value'
        TYPE[ty] += 1
        gvs = [v for v in flat(gv) if v not in (None, '')] or [gv]
        if all(seen(v, tooltxt) for v in gvs): kind = 'seen_tool'
        elif all(seen(v, tooltxt + ' ' + usertxt) for v in gvs): kind = 'seen_user'
        elif any(seen(v, tooltxt + ' ' + usertxt) for v in gvs): kind = 'partly_seen'
        else: kind = 'not_seen'
        KIND[kind] += 1; PERTASK[tid][kind] += 1
        avs = [v for v in flat(av) if v not in (None, '')]
        WRONG_SRC['agent value seen in context' if avs and all(seen(v, tooltxt + ' ' + usertxt) for v in avs) else 'agent value not in context / empty'] += 1
        if len(EX[(base(n), k, kind)]) < 2: EX[(base(n), k, kind)].append((tid, str(gv)[:60], str(av)[:60]))
print(f'F2 failed runs (h0): {nrun}; wrong fields {sum(FLD.values())}')
print('gold value visibility before the write:', dict(KIND.most_common()))
print('agent wrong value:', dict(WRONG_SRC))
print('field types:', dict(TYPE.most_common()))
import statistics
print(f'required docs retrieved before the write: median {statistics.median(RET):.0%}, mean {sum(RET)/len(RET):.0%}, runs with >=50%: {sum(r >= .5 for r in RET)}/{len(RET)}')
print('\nfields:')
for (t, k), v in FLD.most_common(): print(f'  {v:3d} {t}.{k}')
print('\nper task:'); [print(f'  {t} {dict(c)}') for t, c in sorted(PERTASK.items())]
print('\nexamples (task, gold, agent):')
for key, v in sorted(EX.items()): print(f'  {key}: {v}')
