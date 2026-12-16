"""Task cards part A (harness side): every recorded run of the 65 TRAIN|DIAG tasks under every harness pool we have, with reward.
Test tasks are skipped by DIRECTORY NAME before any file is opened. -> run/runs_inventory.json [{pool, tid, reward, trial}]"""
import json, glob, os, re, sys
sys.path.insert(0, '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-replay-1215')
src = open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/causal-evolve-v9/bench_t3.py').read()
OK = set(re.findall(r'"(task_\d+)"', src[src.index('TRAIN = ['):src.index(']', src.index('TRAIN = ['))])) | \
     set(re.findall(r'task_\d+', open('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/tau3-split/diagnostic_tasks.txt').read()))
roots = {p: f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{p}' for p in os.listdir('/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs') if os.path.isdir(f'/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/{p}')}
V9 = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/causal-evolve-v9/runs/t3_v9'
for r in sorted(glob.glob(V9 + '/round_*')): roots['v9-' + os.path.basename(r)] = r
for r in ('ahe_exp', 'ahe_exp_private'): roots['v9run-' + r] = V9 + '/' + r
out = []
for pool, root in sorted(roots.items()):
    for dp, dns, fns in os.walk(root):
        b = os.path.basename(dp); m = re.match(r'(task_\d+)__', b)
        if m:
            dns[:] = []
            if m.group(1) not in OK: continue
            p = dp + '/agent/tau2_simulation.json'
            try: d = json.load(open(p))
            except Exception: continue
            ri = d.get('reward_info') or {}
            out.append(dict(pool=pool, tid=m.group(1), reward=ri.get('reward'), term=d.get('termination_reason'), trial=dp))
json.dump(out, open('run/runs_inventory.json', 'w'))
import collections
c = collections.defaultdict(lambda: [0, 0])
for r in out: c[r['pool']][0] += 1; c[r['pool']][1] += (r['reward'] or 0) >= 1
for p, (n, k) in sorted(c.items()): print(f'{p:28s} runs {n:5d} pass {k / max(1, n):.2f} tasks {len({r["tid"] for r in out if r["pool"] == p})}')
