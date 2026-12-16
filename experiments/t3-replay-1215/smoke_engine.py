"""technical smoke of the replay engine (not an experiment): resample 2 F2 wrong-write contexts and 1 090 draft context
with no note (k=2) and with the 090 B filler (k=1); print terminal kinds. Checks: request accepted, reads executed, stops."""
import json, sys, os, collections
sys.path.insert(0, '.'); import replay as R
env = dict(x.split('=', 1) for x in open('run/server.env').read().split())
rp = R.Replayer(env['BASE'], open('run/.vkey').read().strip())
FILL = ("No additional details are attached to this note. " * 20)[:960].rstrip()
rows = [json.loads(l) for l in open('run/contexts_f2.jsonl')]
pick = [r for r in rows if r['first_wrong_in_run']][:2]
D090 = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-present-1214/run/main1/2026-12-14__17-33-43/task_090__09e76bac'
L = R.llm_calls(D090); draft = json.load(open(D090 + '/agent/bridge_meta.json'))['present']['draft']
ci = next(i for i, c in enumerate(L) if (c['outputs'].get('content') or '').strip() == draft.strip())
cases = [(r['trial'], r['call_idx'], r['tid']) for r in pick] + [(D090, ci, 'task_090')]
for trial, ci, tid in cases:
    L = R.llm_calls(trial); sim = json.load(open(trial + '/agent/tau2_simulation.json')); dd = R.trial_dedup(L)
    rec = L[ci]['outputs']; rk = 'write' if rec.get('tool_calls') else 'message'
    print(f'== {tid} call {ci} recorded={rk} {str(rec.get("tool_calls") or rec.get("content"))[:160]}')
    for note, k in ((None, 2), (FILL, 1)):
        for s in range(k):
            o = R.Replayer.run(rp, L[ci], sim, tid, dd, note=note)
            print('  ', 'none' if note is None else 'B', o['kind'], 'reads', [x['name'] for x in o['reads']], json.dumps(o.get('args') or o.get('content', ''))[:200])
