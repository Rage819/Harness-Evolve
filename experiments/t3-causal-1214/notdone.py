"""Decompose failed runs with NO wrong agent write (first divergence = something not done). $0.
Customer-side missing: was the tool given / recommended? did the customer call it? with what (wrong args = agent's
identification/recommendation was wrong)?  Out of steps: what the last 30 agent calls were (looping signature)."""
import json, re, collections, runpy, io, contextlib, os
X = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(X + '/failure_census.py')
with contextlib.redirect_stdout(io.StringIO()): h = runpy.run_path(X + '/contrast_mine.py')
T, gold, unpack, keep, match, paths, first_event = g['T'], g['gold'], g['unpack'], g['keep'], g['match'], g['paths'], h['first_event']
base = lambda n: re.sub(r'_\d+$', '', str(n))
U = collections.Counter(); UT = collections.defaultdict(collections.Counter); S = collections.Counter(); S2 = collections.Counter()
O = collections.Counter(); n_nd = 0
for split, p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in T or not d.get('reward_info') or (d['reward_info'].get('reward') or 0) >= 1: continue
    if first_event(d, tid) is not None: continue
    n_nd += 1
    G = gold(tid); rem = list(G); calls = []; gave = set(); ucalls = collections.defaultdict(list); transfer = False
    for m in d['messages']:
        if m['role'] not in ('assistant', 'user'): continue
        for tc in m.get('tool_calls') or []:
            if tc['name'] == 'transfer_to_human_agents': transfer = True
            n, x = unpack(tc['name'], tc.get('arguments'))
            if m['role'] == 'assistant':
                calls.append(base(n))
                if n.startswith('give:'): gave.add(n[5:])
            else: ucalls[n].append(x)
            if keep(n):
                j = next((k for k, gg in enumerate(rem) if gg['role'] == m['role'][0] and match(gg, n, x)), None)
                if j is not None: rem.pop(j)
    miss_u = [r for r in rem if r['role'] == 'u']; miss_a = [r for r in rem if r['role'] == 'a']
    if d.get('termination_reason') == 'max_steps':
        cat = 'out of steps'
        last = calls[-30:]; top = collections.Counter(last).most_common(1)[0] if last else ('-', 0)
        S[('repeats one call >=10 of last 30' if top[1] >= 10 else 'mixed calls') ] += 1; S2[top[0]] += 1
    elif miss_u and not miss_a:
        t = miss_u[0]['tool']
        if ucalls.get(t): sub = 'customer DID call it, wrong args (agent mis-identified/recommended)'
        elif t.startswith(('apply_for', 'submit_referral')) or ('give:' + t) not in {('give:' + x) for x in gave} and not any(gg['tool'] == 'give:' + t for gg in G):
            sub = 'customer-own tool never used (agent did not lead customer to it)' if not transfer else 'customer-own tool never used, transfer happened'
        elif t not in gave: sub = 'agent never GAVE the tool' + (' (transferred)' if transfer else '')
        else: sub = 'tool given, customer never called it'
        cat = 'customer-side: ' + sub; UT[sub][base(t)] += 1
    elif miss_a:
        cat = 'agent-side missing: ' + ('after transfer' if transfer else 'no transfer, conversation ended')
        UT[cat][base(miss_a[0]['tool'])] += 1
    else: cat = 'all gold matched, still DB mismatch'
    O[cat] += 1
print(f'failed runs with no wrong agent write: {n_nd}')
for k, v in O.most_common(): print(f'  {v:4d} ({v/n_nd:4.0%})  {k}')
print('\n  out-of-steps signature:', dict(S), ' most repeated call:', S2.most_common(6))
for k, c in UT.items(): print(f'  [{k}] tools:', c.most_common(5))
