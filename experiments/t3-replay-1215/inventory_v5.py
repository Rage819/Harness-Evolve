"""Run inventory for v5 (auto-written notes): per target task, runs / passes by pool. TRAIN|DIAG only; reads tau2_simulation.json reward only."""
import json, glob, gzip, collections
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
paths = [('train', json.loads(l)['trial_dir']) for l in gzip.open(HE + '/experiments/causal-evolve-v9/runs/t3_v9/round_00/graphs.jsonl.gz', 'rt')]
for pool in ('E1v2-h0-diag', 'orion-consist-E1v2h0'):
    paths += [(pool, p.rsplit('/agent/', 1)[0]) for p in glob.glob(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{pool}/*/task_*/agent/tau2_simulation.json')]
TG = {'task_090', 'task_020', 'task_027', 'task_061', 'task_054', 'task_086', 'task_085'}
C = collections.defaultdict(collections.Counter); out = []
for src, d in paths:
    try: s = json.load(open(d + '/agent/tau2_simulation.json'))
    except Exception: continue
    t = s.get('task_id')
    if t not in TG or not s.get('reward_info'): continue
    ok = (s['reward_info'].get('reward') or 0) >= 1
    C[t][(src, 'pass' if ok else 'fail')] += 1; out.append(dict(tid=t, src=src, trial=d, passed=ok))
for t in sorted(C): print(t, dict(C[t]))
json.dump(out, open(HE + '/experiments/t3-replay-1215/run/inventory_v5.json', 'w'))
