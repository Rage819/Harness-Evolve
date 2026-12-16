"""SWE-bench Pro V2 runner of the v7 loop (= bench_aw.py's interface: task_num / row_seed / usersim / run-row / ledger).
One row = one task x k trials of one workspace, run exactly like the V2 h0 pilot (experiments/swe-pilot/swe_pilot.sbatch
preset pro2 + pilot_state.py write_config): harbor_local.py with local apptainer containers, NexAULocal on the host with
the workspace's code_agent.yaml, Qwen3.8-27B on this job's vLLM, V2 replay grading in a fresh container. The container
environment (HB_* variables, CPU pool, SIF cache) is set by the job wrapper (cevo_swe_vllm.sh, copied from
swe_pilot.sbatch). Only V2 train / dev tasks are accepted (adapters/swe.check_task).

Trial seeds: trial j of a row gets the NexAULocal sampling seed row_seed x SEED_STRIDE + j, so no two runs of the loop
share a seed (k <= SEED_STRIDE). [12-10 review] Each trial is its own one-trial harbor job <dir>/jobs/t<j> and takes one
of SWE_SLOTS (12) node-wide trial slots before it starts, so exactly 12 trials are in flight like AHE / MH whatever the
rows' k; an unfinished trial job is resumed by the next piece (harbor resume -f for infra failures).
Image: pulled once per node under the same per-image flock as the pilot (pull_one.sh), before the trials start.
Cost: no simulated user; the only paid calls are the loop's Haiku stages (<out>/cost_ledger.json).

CLI (HE root, inside the job wrapper's environment):
  .venv/bin/python experiments/causal-evolve-v9/bench_swe.py run-row ARM TASK WS DIR K SEED [--per N]
  .venv/bin/python experiments/causal-evolve-v9/bench_swe.py ledger --config CFG [--check launch|hard --tsv TSV --k K]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

X = Path(__file__).resolve().parent
HE = X.parents[1]
L = HE / ".claude/worktrees/gate-diagnosis/experiments/tb-feasibility/local"   # harbor_local.py, nexau_local_agent.py
TOOLS = HE / "experiments/swe-pilot"                                           # pull_one.sh (shared, read only)
sys.path.insert(0, str(HE / "experiments/swe-common"))
import bench as _SWE_BENCH  # noqa: E402  (12-10: SWE_BENCH rebench default | pro2)
DATASET = Path(_SWE_BENCH.cfg()["dataset"])   # = SWE_DATASET when set (cfg() refuses a mismatch)
SEED_STRIDE = 20
PURPOSE = {"rows": 0, "gate": 1, "final": 2}


def _tasks() -> list:
    sys.path.insert(0, str(X))
    from adapters.swe import SWEAdapter
    a = SWEAdapter()
    return a.tasks("evolution") + a.tasks("diagnostic")


def task_num(t: str) -> int:
    """Index of the task in train (sorted) then dev (sorted): 0..199."""
    return _tasks().index(t)


def row_seed(base: int, purpose: str, rnd: int, task: str, block: int = 0) -> int:
    assert 0 <= block < 10 and 0 <= rnd < 100
    return int(base) + PURPOSE[purpose] * 1_000_000 + rnd * 10_000 + task_num(task) * 10 + block


def image_of(task: str) -> str:
    m = re.search(r'^docker_image\s*=\s*"([^"]+)"', (DATASET / task / "task.toml").read_text(), re.M)
    img = m.group(1)
    return img if ":" in img.rsplit("/", 1)[-1] else img + ":latest"


def pull(task: str, log: Path) -> int:
    """The task's SIF in the node cache (HB_SIF_CACHE), under the per-image lock (as swe_pilot.sbatch pull_all)."""
    cache = Path(os.environ.get("HB_SIF_CACHE", "/tmp/yux-hb/sif"))
    cache.mkdir(parents=True, exist_ok=True)
    img = image_of(task)
    safe = img.replace("/", "_").replace(":", "_")
    if (cache / f"{safe}.sif").exists():
        return 0
    jid = os.environ.get("PBS_JOBID") or os.environ.get("SLURM_JOB_ID") or f"local{os.getpid()}"
    cmd = ["flock", str(cache / f"{safe}.lock"), "bash", str(TOOLS / "pull_one.sh"), task, img, str(cache / f"{safe}.sif"),
           f"/tmp/yux-hb/oci_{jid}", jid, str(log)]
    return subprocess.run(cmd).returncode


def job_config(ws: Path, task: str, seed: int, jobs_dir: Path, job_name: str, served: str) -> dict:
    """The harbor JobConfig of ONE trial (= pilot_state.write_config phase h0, workspace and seed changed)."""
    from harbor.models.environment_type import EnvironmentType
    from harbor.models.job.config import JobConfig, OrchestratorConfig, RetryConfig
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig
    agents = [AgentConfig(import_path="nexau_local_agent:NexAULocal", model_name=served,
                          kwargs={"config_path": str(Path(ws) / "code_agent.yaml"), "seed": int(seed)})]
    cfg = JobConfig(job_name=job_name, jobs_dir=jobs_dir, n_attempts=1, timeout_multiplier=1.0,
                    orchestrator=OrchestratorConfig(n_concurrent_trials=1, retry=RetryConfig(max_retries=0)),
                    environment=EnvironmentConfig(type=EnvironmentType.E2B, delete=True),
                    agents=agents, tasks=[TaskConfig(path=DATASET / task)])
    return json.loads(cfg.model_dump_json())


# [12-10 review] trial slots: AHE / MH keep exactly SWE_SLOTS (12) trials in flight; rows of our loop have 1..11
# trials, so a row-count limit (PAR) left only ~6 in flight after round 1 (lighter vLLM load = a looser time budget
# than the baselines). Every trial now takes one of SWE_SLOTS node-wide flock slots of this job before it starts.
def slot_dir() -> Path:
    jid = os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID") or "local"
    d = Path(os.environ.get("SWE_SLOT_DIR") or f"/tmp/yux-hb/slots_{jid}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def acquire_slot(poll: float = 5.0) -> int:
    import fcntl
    n = int(os.environ.get("SWE_SLOTS", "12"))
    d = slot_dir()
    while True:
        for i in range(n):
            fd = os.open(str(d / f"s{i}"), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                os.close(fd)
        time.sleep(poll)


RERUN_EXC = ("CancelledError", "ImagePullError", "HBInfraError")


def trial_exc(t: Path):
    """exception_type of a trial's result.json (None = no exception). [12-10 review] exact type, as pilot_state.py and
    harbor resume -f: an AgentTimeoutError's traceback contains 'CancelledError', so a substring test on
    exception.txt would count every timeout as an infra failure (never rerun by -f -> the row never completes)."""
    try:
        return (json.loads((t / "result.json").read_text()).get("exception_info") or {}).get("exception_type")
    except Exception:  # noqa: BLE001
        return "unreadable"


def trials_done(jd: Path) -> int:
    """Trials of the row's harbor job(s) with a result.json and no infra exception that a resume would rerun."""
    n = 0
    for t in jd.glob("*__*"):
        if not t.is_dir() or not (t / "result.json").exists():
            continue
        if trial_exc(t) in RERUN_EXC + ("unreadable",):
            continue
        n += 1
    return n


def trial_job(d: Path, j: int) -> Path:
    return d / "jobs" / f"t{j}"


def run_trial(d: Path, ws: Path, task: str, j: int, seed: int, served: str, env: dict, procs: list) -> bool:
    """Trial j of the row as its own one-trial harbor job (jobs/t<j>), started or resumed, inside one trial slot."""
    jd = trial_job(d, j)
    if trials_done(jd) >= 1:
        return True
    fd = acquire_slot()
    try:
        if (jd / "config.json").exists():   # resume: a finished trial is kept, an infra failure / unfinished one rerun
            cmd = [sys.executable, str(L / "harbor_local.py"), "jobs", "resume", "-p", str(jd)] + \
                  [x for e in RERUN_EXC for x in ("-f", e)]
        else:
            cfgp = d / f"t{j}.config.json"
            cfgp.write_text(json.dumps(job_config(ws, task, int(seed) * SEED_STRIDE + j, d / "jobs", f"t{j}", served),
                                       indent=1))
            cmd = [sys.executable, str(L / "harbor_local.py"), "jobs", "start", "-c", str(cfgp)]
        with open(d / f"harbor_t{j}.log", "a") as fh:
            p = subprocess.Popen(cmd, cwd=str(HE), env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
            procs.append(p)
            p.wait()
    finally:
        os.close(fd)
    return trials_done(jd) >= 1


def run_row(arm, task, ws, d, k, seed, per) -> int:
    d, ws = Path(d), Path(ws)
    if (d / "done").exists():
        print(f"skip {arm} {task}")
        return 0
    from adapters.swe import check_task
    check_task(task)
    import guard_swe as guard
    hits = guard.check(ws)
    if hits:
        print(f"guard failed {ws}: {hits[:3]}")
        return 1
    if int(k) > SEED_STRIDE:
        print(f"k={k} > SEED_STRIDE {SEED_STRIDE}: refusing (seeds would overlap)")
        return 1
    served = os.environ.get("LLM_MODEL")
    if not served:
        print("LLM_MODEL not set (run inside the vLLM job wrapper)")
        return 1
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "row.json").exists():
        (d / "row.json").write_text(json.dumps({"arm": arm, "task": task, "ws": str(ws), "k": int(k), "seed": int(seed),
                                                "trial_seeds": [int(seed) * SEED_STRIDE + j for j in range(int(k))],
                                                "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    if pull(task, d / "pull.log") != 0:
        print(f"pull failed {task}")
        return 1
    env = dict(os.environ, PYTHONPATH=f"{HE / 'scripts'}:{L}")
    procs: list = []

    def stop(signum, frame):   # job end / STOP: harbor's own handler cancels its trial; resumed by the next piece
        for p in procs:
            with contextlib.suppress(Exception):
                os.killpg(p.pid, signal.SIGTERM)
        os._exit(3)
    signal.signal(signal.SIGTERM, stop)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, min(int(k), int(per)))) as ex:
        oks = list(ex.map(lambda j: run_trial(d, ws, task, j, seed, served, env, procs), range(int(k))))
    n = sum(trials_done(trial_job(d, j)) >= 1 for j in range(int(k)))
    ok = n >= int(k)
    print(f"eval {arm} {task} k={k} seed={seed} trials={n} complete={ok} {time.strftime('%H:%M')}")
    if ok:
        (d / "done").write_text("")
        return 0
    return 1


# ------------------------------------------------------------------ cost: Haiku stages only (no simulated user)
def usersim(out: Path) -> dict:
    return {"loop": {"usd": 0.0, "n": 0}, "final": {"usd": 0.0, "n": 0}}


def ledger(c: dict) -> dict:
    out = Path(c["out"])
    try:
        haiku = json.loads((out / "cost_ledger.json").read_text())["spent"]
    except Exception:  # noqa: BLE001
        haiku = 0.0
    return {"haiku_stages": round(haiku, 4), "loop_spent": round(haiku, 4), "loop_cap": c["haiku"]["total_cap"],
            "final_spent": 0.0, "final_cap": c["usersim"]["final_cap"]}


def check(c: dict, kind: str, tsv: Path | None = None, k: int = 0) -> tuple[bool, str]:
    L_ = ledger(c)
    return L_["loop_spent"] < L_["loop_cap"], f"loop spent {L_['loop_spent']:.4f} vs cap {L_['loop_cap']}"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run-row")
    for a in ("arm", "task", "ws", "dir", "k", "seed"):
        r.add_argument(a)
    r.add_argument("--per", type=int, default=int(os.environ.get("PER", "20")))   # trials of a row at once (slots cap the node)
    lg = sub.add_parser("ledger")
    lg.add_argument("--config", required=True)
    lg.add_argument("--check", choices=["launch", "hard"])
    lg.add_argument("--tsv")
    lg.add_argument("--k", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "run-row":
        sys.exit(run_row(a.arm, a.task, a.ws, a.dir, a.k, a.seed, a.per))
    import loop
    c = loop.load_config(a.config)
    if a.check:
        ok, msg = check(c, a.check, Path(a.tsv) if a.tsv else None, a.k)
        print(("LEDGER OK " if ok else "LEDGER STOP ") + a.check + ": " + msg, flush=True)
        sys.exit(0 if ok else 3)
    print(json.dumps(ledger(c), indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(X))
    main()
