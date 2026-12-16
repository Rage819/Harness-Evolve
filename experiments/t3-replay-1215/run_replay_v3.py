"""t3-replay v3 runner (PREREG_v3.md; = run_replay.py + action gate). usage: python run_replay.py <jobs.jsonl> <out.jsonl> [--conc 12]
Each job: {job_id, family, trial, tid, call_idx, arm, note (str|None), sample}. Resumable: skips job_ids already in out.
Jobs of the same context are submitted together so vLLM prefix caching is reused. Runs in the tau2 venv."""
import json, sys, os, time, threading, argparse, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import replay as R, replay_gate as RG
ap = argparse.ArgumentParser(); ap.add_argument('jobs'); ap.add_argument('out'); ap.add_argument('--conc', type=int, default=12)
a = ap.parse_args()
X = os.path.dirname(os.path.abspath(__file__))
env = dict(x.split('=', 1) for x in open(X + '/run/server.env').read().split())
rp = RG.GateReplayer(env['BASE'], open(X + '/run/.vkey').read().strip())
jobs = [json.loads(l) for l in open(a.jobs)]
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        try:
            o = json.loads(l)
            if o.get('kind') != 'error': done.add(o['job_id'])   # REVIEW_1 #6: errors are re-run
        except Exception: pass
todo = [j for j in jobs if j['job_id'] not in done]
print(f'jobs {len(jobs)}, done {len(done)}, todo {len(todo)}', flush=True)
cache = {}; lock = threading.Lock(); wlock = threading.Lock()
def ctx(trial):
    with lock:
        if trial not in cache:
            L = R.llm_calls(trial); cache[trial] = (L, json.load(open(trial + '/agent/tau2_simulation.json')), R.trial_dedup(L))
        return cache[trial]
def one(j):
    L, sim, dd = ctx(j['trial']); t0 = time.time()
    try: o = rp.run(L[j['call_idx']], sim, j['tid'], dd, note=j.get('note'), ipc_id='ipc_' + j['job_id'][-8:], header=j.get('header_text') or (R.HEADER_WRITE if j.get('header') == 'write' else R.HEADER), gate=j.get('gate'))
    except Exception as e: o = dict(kind='error', error=repr(e)[:500], tb=traceback.format_exc()[-800:])
    o.update(job_id=j['job_id'], secs=round(time.time() - t0, 1))
    with wlock:
        with open(a.out, 'a') as f: f.write(json.dumps(o) + '\n')
    return o['kind']
n = 0; t0 = time.time()
with ThreadPoolExecutor(a.conc) as ex:
    futs = [ex.submit(one, j) for j in todo]
    for fu in as_completed(futs):
        n += 1
        if n % 20 == 0 or n == len(todo): print(f'{time.strftime("%H:%M")} {n}/{len(todo)} ({n / (time.time() - t0) * 60:.1f}/min)', flush=True)
