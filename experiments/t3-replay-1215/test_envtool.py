import json, sys
sys.path.insert(0, '.'); import envtool
d = sys.argv[1]
sim = json.load(open(d + '/agent/tau2_simulation.json'))
# recorded KB_search calls: re-run each one at the state just before it and compare content
msgs = sim['messages']; nt = nu = 0; checked = same = 0
for i, m in enumerate(msgs):
    if m['role'] == 'assistant' and m.get('tool_calls'):
        for tc in m['tool_calls']:
            if tc['name'] in ('KB_search', 'get_user_information_by_name') and checked < 4:
                rec = next(x for x in msgs[i + 1:] if x['role'] == 'tool' and x['id'] == tc['id'])
                E = envtool.Env(sim['task_id'], sim, nt, nu)
                out = E.call(tc['name'], tc['arguments'])
                checked += 1; import re; strip=lambda s: re.sub(r'\[Timing:[^\]]*\]', '', s); same += strip(out) == strip(rec['content'])
                print(tc['name'], 'prefix', E.n_prefix, 'identical' if strip(out) == strip(rec['content']) else f'DIFF {out[:120]!r} vs {rec["content"][:120]!r}')
    if m['role'] == 'tool' and m.get('requestor', 'assistant') == 'assistant': nt += 1
    if m['role'] == 'user' and m.get('content') and not m.get('tool_calls'): nu += 1
print('checked', checked, 'identical', same)
