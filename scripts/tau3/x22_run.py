"""2x2 retest driver (docs/x22_chg1_chg2_prereg.md): 4 blocks x 4 arms x k=2 on 7 tasks, arm order rotated per block,
one seed per block shared by arms. Resumable: a block-arm with a 'done' marker is skipped."""
import os
import subprocess
import sys
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
E = HE / "experiments/he-tau3-e2e-loop/runs"
OUT = HE / "experiments/x22-chg1-chg2"
ARMS = {"h0": E / "iteration_001/input/workspace", "h0c1": OUT / "ws/h0c1",
        "h3": E / "iteration_004/input/workspace", "h1": E / "iteration_002/input/workspace"}
TASKS = ["task_083", "task_044", "task_028", "task_101", "task_095", "task_002", "task_090"]
SEEDS = [310, 311, 312, 313]
TAU_PY = os.environ["TAU"] + "/.venv/bin/python"
USER_ARGS = '{"thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}'


def cmd_for(arm, b, seed, d):
    return [TAU_PY, str(HE / "scripts/tau3/run_eval.py"), "--workspace", str(ARMS[arm]), "--jobs-dir", str(d / "jobs"),
            "--tasks", *TASKS, "-k", "2", "--n-concurrent", os.environ.get("CONC", "4"), "--retrieval-config", "bm25",
            "--seed", str(seed), "--user-llm-args", USER_ARGS]


def main():
    """PAR=1 (continuation, prereg deviation note): the arms of one block run side by side, each at CONC, so the
    server sees len(arms)*CONC sequences; blocks stay sequential and paired by seed. A partial block-arm (no 'done')
    is rerun into a fresh jobs dir; the analysis reads only block-arms with 'done'."""
    names = list(ARMS)
    if os.environ.get("ARMPAR") == "1":
        return arm_parallel(names)
    par = os.environ.get("PAR") == "1"
    for b, seed in enumerate(SEEDS):
        order = names[b:] + names[:b]
        todo = []
        for arm in order:
            d = OUT / "runs" / arm / f"block{b}"
            if (d / "done").exists():
                continue
            if d.exists():
                d.rename(d.with_name(f"block{b}.partial-{int(__import__('time').time())}"))
            d.mkdir(parents=True, exist_ok=True)
            todo.append((arm, d))
        if par:
            procs = [(arm, d, subprocess.Popen(cmd_for(arm, b, seed, d), cwd=str(HE), stdout=open(d / "run_eval.log", "w"),
                                               stderr=subprocess.STDOUT)) for arm, d in todo]
            res = [(arm, d, p.wait()) for arm, d, p in procs]
        else:
            res = []
            for arm, d in todo:
                with open(d / "run_eval.log", "w") as lf:
                    res.append((arm, d, subprocess.run(cmd_for(arm, b, seed, d), cwd=str(HE), stdout=lf, stderr=subprocess.STDOUT).returncode))
        for arm, d, rc in res:
            print(f"block{b} {arm} seed={seed} rc={rc} par={par}", flush=True)
            if rc == 0:
                (d / "done").touch()


def arm_worker(arm):
    """ARMPAR=1: one worker per arm runs its 4 blocks in order; all arms run at the same time, so they share the
    same server load and time window. Seeds still pair arms within a block."""
    for b, seed in enumerate(SEEDS):
        d = OUT / "runs" / arm / f"block{b}"
        if (d / "done").exists():
            continue
        if d.exists():
            d.rename(d.with_name(f"block{b}.partial-{int(__import__('time').time())}"))
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "run_eval.log", "w") as lf:
            rc = subprocess.run(cmd_for(arm, b, seed, d), cwd=str(HE), stdout=lf, stderr=subprocess.STDOUT).returncode
        print(f"block{b} {arm} seed={seed} rc={rc} armpar", flush=True)
        if rc == 0:
            (d / "done").touch()


def arm_parallel(names):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(len(names)) as ex:
        list(ex.map(arm_worker, names))


if __name__ == "__main__":
    sys.exit(main())
