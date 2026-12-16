"""Balanced arm assignment, keyed by '<task_id>|<tau2 trial seed>' (tau2 runner/batch.py: random.seed(seed);
seeds = [random.randint(0, 1000000) for _ in range(num_trials)]; the same list for every task of one tau2 run).
Run 1: task_090, base seed 1214, 112 trials -> A0 24, B 32, D 24, F 32. Run 2: 079/080/086/092/091, base seed 1215,
12 trials -> A0 6, F 6 per task. Arms shuffled with random.Random(20261214)."""
import json, random, hashlib
def seeds(base, n):
    random.seed(base); s = [random.randint(0, 1000000) for _ in range(n)]
    assert len(set(s)) == n, 'duplicate trial seeds'
    return s
R = random.Random(20261214); out = {}
s1 = seeds(1214, 112); arms = ['A0'] * 24 + ['B'] * 32 + ['D'] * 24 + ['F'] * 32; R.shuffle(arms)
out.update({f'task_090|{s}': a for s, a in zip(s1, arms)})
s2 = seeds(1215, 12)
for t in ['task_079', 'task_080', 'task_086', 'task_092', 'task_091']:
    a = ['A0'] * 6 + ['F'] * 6; R.shuffle(a); out.update({f'{t}|{s}': x for s, x in zip(s2, a)})
cfg = {'assign': out}
open('present_cfg.json', 'w').write(json.dumps(cfg, indent=0, sort_keys=True))
print(len(out), 'keys; sha256', hashlib.sha256(open('present_cfg.json', 'rb').read()).hexdigest())
