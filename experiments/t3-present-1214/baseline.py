"""Primary metric on existing runs (TRAIN|DIAG only): for each gold order_debit_card account, the first SUCCESSFUL
executed order on that account has all four fields (delivery_option, delivery_fee, card_design, design_fee) = gold.
Missing order = wrong (ITT). Per task: h0 runs vs evolved (v9 round>=1)."""
import json, re, runpy, io, contextlib, collections, sys
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214/failure_census.py')
paths, unpack, T, norm = g['paths'], g['unpack'], g['T'], g['norm']
F4 = ('delivery_option', 'delivery_fee', 'card_design', 'design_fee')
def gold_orders(tid):
    out = {}
    for a in T[tid]['evaluation_criteria'].get('actions') or []:
        if a['name'] == 'call_discoverable_agent_tool' and a['arguments'].get('agent_tool_name', '').startswith('order_debit_card'):
            x = json.loads(a['arguments']['arguments']); out[x['account_id']] = x
    return out
def score(d):
    tid = d['task_id']; G = gold_orders(tid); msgs = d['messages']; first = {}
    res = {m.get('id'): m.get('content') or '' for m in msgs if m['role'] == 'tool'}
    for m in msgs:
        if m['role'] != 'assistant': continue
        for tc in m.get('tool_calls') or []:
            n, x = unpack(tc['name'], tc.get('arguments'))
            if re.sub(r'_\d+$', '', n) != 'order_debit_card': continue
            r = res.get(tc['id'], '')
            if r.lower().startswith('error') or '"error"' in r.lower()[:40]: continue
            first.setdefault(x.get('account_id'), x)
    fields = {}
    for aid, gx in G.items():
        w = first.get(aid)
        fields[aid] = {f: (w is not None and str(norm(w.get(f))) == str(norm(gx.get(f)))) for f in F4}
    return all(all(v.values()) for v in fields.values()), fields
if __name__ == '__main__':
    S = collections.defaultdict(lambda: collections.defaultdict(list))
    for split, p in paths:
        try: d = json.load(open(p))
        except Exception: continue
        tid = d.get('task_id')
        if tid not in T or not d.get('reward_info') or not gold_orders(tid): continue
        grp = 'h0' if ('round_00' in p or split != 'train') else 'evolved'
        ok, f = score(d); S[tid][grp].append(ok)
        S[tid][grp + '_deliv'].append(all(v['delivery_option'] and v['delivery_fee'] for v in f.values()))
    for tid in sorted(S):
        s = S[tid]
        print(tid, '  '.join(f"{k}: {sum(v)}/{len(v)}" for k, v in sorted(s.items())))
