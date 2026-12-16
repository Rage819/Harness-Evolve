"""faithfulness: for recorded read calls in a trial, restore env, execute, wrap like the harness, compare with the tracer's tool message."""
import json, sys, re
sys.path.insert(0, '.'); import replay as R, envtool
d = sys.argv[1]; sim = json.load(open(d + '/agent/tau2_simulation.json')); L = R.llm_calls(d)
strip = lambda s: re.sub(r'\[Timing:[^\]]*\]', '', s)
ok = n = 0
for i in range(len(L) - 1):
    out = L[i]['outputs']; nxt = L[i + 1]['inputs']['messages']
    for tc in (out.get('tool_calls') or []):
        name = tc['function']['name']; args = json.loads(tc['function']['arguments'] or '{}')
        if not R.is_read(name, args) or n >= 60: continue
        rec = next((m for m in nxt if m['role'] == 'tool' and m.get('tool_call_id') == tc['id']), None)
        if rec is None: continue
        ctx = L[i]['inputs']['messages']; nt, nu = R.counts(ctx)
        seen, k, _ = R.kb_state(ctx); st = {'seen': seen, 'k': k, 'dedup': R.trial_dedup(L)}
        res = envtool.Env(sim['task_id'], sim, nt, nu).call(name, args, tc['id'])
        mine = R.wrap(name, res, st); n += 1; same = strip(mine) == strip(rec['content']); ok += same
        print(name, args if name != 'KB_search' else '', 'SAME' if same else (lambda a,b: (lambda j: f'DIFF at {j}\n  mine {a[max(0,j-150):j+250]!r}\n  rec  {b[max(0,j-150):j+250]!r}')(next((x for x in range(min(len(a),len(b))) if a[x]!=b[x]), min(len(a),len(b)))))(strip(mine), strip(rec['content'])))
print('faithful', ok, '/', n)
