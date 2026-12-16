"""drive3 (rows_rem.tsv after the 12-15 reallocation): rows already exist; claim = O_EXCL marker <row>/claim_r, results go to
<row>/jobs_r (salvaged runs in <row>/salvaged.json). Otherwise as drive2.
drive2: same as drive.py, but rows are CLAIMED atomically (mkdir), so several GPU jobs can share one row list; a row whose
directory already exists (done, or running under another driver) is skipped. Stop file: STOP2.
Run rows (arm task ws dir k seed) of one TSV on this GPU job's vLLM, through AHE's τ³ command (bench_t3.tau3_cmd, unchanged).
No guard (our workspaces = h0 + one middleware, checked by tests). Cost cap: before each row, sum of tau2 user_cost over all
results under run/rows (both GPUs) + est x rows in flight must stay <= CAP ($). Env: SERVER_ENV (run/server_<job>.env), TSV,
PAR (rows at once), PER (simulations per row at once), CAP. Usage (on the GPU node): python drive.py"""
import os, sys, json, time, subprocess, threading, glob, re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HE = Path('/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'); X = HE / 'experiments/t3-memreplay-1215'
sys.path.insert(0, str(HE / 'experiments/causal-evolve-v9')); os.chdir(HE)
import bench_t3 as B
env_line = Path(os.environ['SERVER_ENV']).read_text()
BASE = re.search(r'BASE=(\S+)', env_line).group(1); JOB = re.search(r'JOB=(\S+)', env_line).group(1)
os.environ['VLLM_PORT'] = re.search(r':(\d+)/v1', BASE).group(1); os.environ['VLLM_API_KEY'] = (X / f'run/.vkey_{JOB}').read_text().strip()
PAR, PER, CAP, EST = int(os.environ.get('PAR', 8)), int(os.environ.get('PER', 2)), float(os.environ.get('CAP', 4.0)), 0.006
lock = threading.Lock(); inflight = [0]
CFG = B.exp_config()   # REVIEW S: load once (thread safety)
def spent():
    s = 0.0
    for p in glob.glob(str(X / 'run/rows/**/agent/tau2_simulation.json'), recursive=True):
        try: s += float(json.load(open(p)).get('user_cost') or 0)
        except Exception: pass
    return s
def row(r):
    arm, task, ws, d, k, seed = r; d = Path(d)
    if (d / 'done').exists(): return
    if os.path.exists(X / 'STOP2'): print('STOP2 file: not starting', arm, task, flush=True); return
    with lock:
        if spent() + EST * (inflight[0] + 1) * int(k) > CAP: print('COST CAP: not starting', arm, task, flush=True); return
        inflight[0] += 1
    try:
        try: os.close(os.open(d / 'claim_r', os.O_CREAT | os.O_EXCL | os.O_WRONLY))   # atomic claim
        except FileExistsError: return
        cfg = json.loads(json.dumps(CFG))
        cmd = B.tau3_cmd(cfg, ws, d / 'jobs_r', [task], int(k), PER, int(seed))
        (d / 'row_r.json').write_text(json.dumps({'arm': arm, 'task': task, 'ws': ws, 'k': int(k), 'seed': int(seed), 'cmd': cmd, 'job': JOB,
                                                'started': time.strftime('%F %T')}, indent=1))
        with open(d / 'run_eval.log', 'a') as fh:
            rc = subprocess.Popen(cmd, cwd=str(HE), env=B.sub_env(cfg), stdout=fh, stderr=subprocess.STDOUT, start_new_session=True).wait()
        ok = B.job_complete(d / 'jobs_r', int(k))
        if ok: (d / 'done').write_text('')
        print(time.strftime('%H:%M'), arm, task, 'rc', rc, 'complete', ok, f'spent ${spent():.3f}', flush=True)
    finally:
        with lock: inflight[0] -= 1
rows = [l.rstrip('\n').split('\t') for l in open(os.environ['TSV']) if l.strip()]
if os.path.exists(X / 'STOP2'): sys.exit('STOP2 file')
with ThreadPoolExecutor(PAR) as ex: list(ex.map(row, rows))
print('all rows attempted', time.strftime('%F %T'), f'spent ${spent():.3f}')
