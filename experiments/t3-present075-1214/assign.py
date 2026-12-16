"""Balanced arm assignment, keyed by '<task_id>|<tau2 trial seed>' (tau2 runner/batch.py: random.seed(seed);
seeds = [random.randint(0, 1000000) for _ in range(num_trials)]). Run 1: task_075, base seed 1216, 60 trials ->
A0 6, B 27, F 27 (v2, REVIEW_1 #5). Run 2: task_057, base seed 1217, 16 trials -> A0 8, F 8. Arms shuffled with random.Random(20261215)."""
import json, random, hashlib
def seeds(base, n):
    random.seed(base); s = [random.randint(0, 1000000) for _ in range(n)]
    assert len(set(s)) == n, 'duplicate trial seeds'
    return s
R = random.Random(20261215); out = {}
a = ['A0'] * 6 + ['B'] * 27 + ['F'] * 27; R.shuffle(a); out.update({f'task_075|{s}': x for s, x in zip(seeds(1216, 60), a)})
a = ['A0'] * 8 + ['F'] * 8; R.shuffle(a); out.update({f'task_057|{s}': x for s, x in zip(seeds(1217, 16), a)})
open('present_cfg.json', 'w').write(json.dumps({'assign': out}, indent=0, sort_keys=True))
print(len(out), 'keys; sha256', hashlib.sha256(open('present_cfg.json', 'rb').read()).hexdigest())
