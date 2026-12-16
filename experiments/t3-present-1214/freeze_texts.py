"""Print the F / D / B note texts each stage-1 task would get on its frozen initial DB (appendix, PREREG §3), and the
median F-body length used for B_LEN. Reads only db.json + tasks/<id>.json initial_state of the stage-1 tasks (all
TRAIN|DIAG); user_id = the single user owning the task's initial-state accounts (no gold)."""
import json, statistics, sys
sys.path.insert(0, 'rt'); import present as P
B = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge'
TASKS = ['task_090', 'task_079', 'task_080', 'task_086', 'task_092', 'task_091']
def find(x, key):
    if isinstance(x, dict):
        if key in x and isinstance(x[key], dict): return x[key]
        for v in x.values():
            r = find(v, key)
            if r: return r
    elif isinstance(x, list):
        for v in x:
            r = find(v, key)
            if r: return r
    return None
class DB:
    def __init__(self, accts): self.a = accts
    def model_dump(self): return {'accounts': {'data': self.a}}
base = json.load(open(B + '/db.json'))['accounts']; base = base.get('data', base)
lens = []
for t in TASKS:
    ini = find(json.load(open(f'{B}/tasks/{t}.json')).get('initial_state'), 'accounts') or {}
    ini = ini.get('data', ini)
    uids = {r.get('user_id') for r in ini.values() if isinstance(r, dict)}
    assert len(uids) == 1, (t, uids)
    db = DB({**base, **ini}); acts = [{'kind': 'invoke', 'arguments': {'user_id': next(iter(uids))}}]
    f, _ = P.f_body(db, acts); d, _ = P.d_body(db, acts); lens.append(len(f))
    print(f'################ {t}  (F body {len(f)} chars, D body {len(d)} chars)\n--- F ---\n{f}\n--- D ---\n{d}\n')
print('median F body length:', statistics.median(lens), ' B_LEN in present.py:', P.B_LEN)
print('--- B body ---\n' + P.b_body())
