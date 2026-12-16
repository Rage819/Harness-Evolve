"""t3-loopbreak analysis (PREREG.md). pass = tau2 reward >= 1. PRIMARY 1 = max_steps share (record), PRIMARY 2 = pass; LOOP - H0, mean over tasks of per-task pass-rate differences,
90% CI bootstrap over tasks (4000, seed 1215). HELPS if CI low > 0; DOES NOT HELP if CI high < .05; else UNDECIDED.
MEDIATOR: share of runs ending in max_steps (LOOP - H0), same bootstrap. Detector log: runs with >= 1 'detect', acted vetoes."""
import json, glob, os, random, collections, re
X = os.path.dirname(os.path.abspath(__file__))
R = collections.defaultdict(lambda: collections.defaultdict(list)); MS = collections.defaultdict(lambda: collections.defaultdict(list)); FIRE = collections.Counter(); INFRA = collections.Counter()
for arm in ('loop', 'h0'):
    for p in glob.glob(f'{X}/run/rows/{arm}/task_*/jobs/*/task_*/agent/tau2_simulation.json'):
        t = p.split('/rows/')[1].split('/')[1]
        if not re.fullmatch(r'task_\d+', t): continue
        d = json.load(open(p))
        if not d.get('reward_info') or str(d.get('termination_reason')) in ('agent_error', 'user_error', 'infrastructure_error', 'error'): INFRA[arm] += 1; continue
        R[arm][t].append(float((d['reward_info'].get('reward') or 0) >= 1)); MS[arm][t].append(float(d.get('termination_reason') == 'max_steps'))
        lb = os.path.dirname(p) + '/loopbreak.jsonl'
        if os.path.exists(lb) and any(json.loads(l).get('acted') for l in open(lb)): FIRE[arm] += 1
ts = sorted(set(R['loop']) & set(R['h0']))
def boot(D, B=4000, seed=1215):
    rng = random.Random(seed); m = lambda v: sum(v) / len(v); diff = [m(D['loop'][t]) - m(D['h0'][t]) for t in ts]
    bs = sorted(sum(rng.choice(diff) for _ in diff) / len(diff) for _ in range(B)); return sum(diff) / len(diff), bs[int(.05 * B)], bs[int(.95 * B)]
L = [f'tasks {len(ts)}; runs ' + ', '.join(f'{a} {sum(map(len, R[a].values()))}' for a in R) + f'; infra excluded {dict(INFRA)}; runs with >= 1 veto {dict(FIRE)}']
d = boot(MS); L.append(f'PRIMARY 1 (execution record) LOOP - H0 max_steps share: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] -> ' + ('CHANGES RECORD' if d[2] < 0 else 'NO CHANGE' if d[1] > -.10 else 'UNDECIDED'))
d = boot(R); L.append(f'PRIMARY 2 (outcome) LOOP - H0 pass: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] -> ' + ('HELPS' if d[1] > 0 else 'DOES NOT HELP (< +.10)' if d[2] < .10 else 'UNDECIDED'))
for t in ts: L.append(f'  {t}: pass loop {sum(R["loop"][t])}/{len(R["loop"][t])} h0 {sum(R["h0"][t])}/{len(R["h0"][t])}; max_steps loop {sum(MS["loop"][t]):.0f} h0 {sum(MS["h0"][t]):.0f}')
os.makedirs(X + '/run', exist_ok=True); open(X + '/run/analysis.txt', 'w').write('\n'.join(L)); print('\n'.join(L))
