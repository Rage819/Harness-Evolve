"""AppWorld runner of the v6 loop (replaces bench_t3.py; loop.py calls task_num / row_seed / usersim, run_rows.sh calls
run-row and ledger). One row = one task x k trials of one workspace, run by scripts/appworld/run_eval.py (read only)
in the AppWorld venv on this job's vLLM, exactly as aw_eval.sbatch / AHE run it (max_steps 50, official prompt,
AppWorld's own evaluator). Only train / dev task ids are accepted (run_eval.py refuses the rest, and so does
adapters/appworld.check_task here).

Trial seeds: run_eval gives trial j the vLLM seed seed_base + j; the loop's row seed (distinct per round, task and on-set
group) is multiplied by SEED_STRIDE, so no two runs of the loop share a seed (k <= SEED_STRIDE).
Cost: AppWorld has no simulated user, so the only paid calls are the loop's Haiku stages (<out>/cost_ledger.json);
ledger / check keep the bench_t3 interface (usersim = 0) so run_rows.sh / run_seed.sh are unchanged in structure.

CLI (HE root):
  .venv/bin/python experiments/causal-evolve-v6-aw/bench_aw.py run-row ARM TASK WS DIR K SEED [--per N]
  .venv/bin/python experiments/causal-evolve-v6-aw/bench_aw.py ledger --config CFG [--check launch|hard --tsv TSV --k K]
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

X = Path(__file__).resolve().parent
HE = X.parents[1]
AW = Path(os.environ.get("APPWORLD_ROOT", "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/appworld"))
AW_PY = AW / ".venv/bin/python"
RUN_EVAL = HE / "scripts/appworld/run_eval.py"   # read only
# [v8 2026-12-11] AW_SPLIT=hf: rows run through experiments/appworld-common/run_eval_hf.py (= run_eval.py, sha pinned,
# with the split_hf evolve allow-list; every split_hf test id refused by run_eval's own check)
if os.environ.get("AW_SPLIT", "std") == "hf":
    RUN_EVAL = HE / "experiments/appworld-common/run_eval_hf.py"
SEED_STRIDE = 20
MAX_STEPS = 50                                   # official; = run_eval default


def _tasks() -> list:
    sys.path.insert(0, str(X))
    from adapters.appworld import SPLITS
    return SPLITS["train"] + SPLITS["dev"]


def task_num(t: str) -> int:
    """Index of the task in the evolution list (train then dev, official order): 0..146."""
    return _tasks().index(t)


PURPOSE = {"rows": 0, "gate": 1, "final": 2}


def row_seed(base: int, purpose: str, rnd: int, task: str, block: int = 0) -> int:
    assert 0 <= block < 10 and 0 <= rnd < 100
    return int(base) + PURPOSE[purpose] * 1_000_000 + rnd * 10_000 + task_num(task) * 10 + block


def run_eval_cmd(ws, jobs_dir, task, k, per, seed) -> list:
    return [str(AW_PY), str(RUN_EVAL), "--workspace", str(ws), "--jobs-dir", str(jobs_dir), "--tasks", task,
            "-k", str(int(k)), "--seed-base", str(int(seed) * SEED_STRIDE), "--n-concurrent", str(int(per)),
            "--max-steps", str(MAX_STEPS), "--redact", "require"]   # refuse to run without redact.py


def job_complete(jobs: Path, k: int) -> bool:
    """A row is complete when one of its run_eval job dirs has finished_at and k trials (as bench_t3: a trial that
    ended in an infrastructure exception is kept as ungraded, passed None, and dropped by the analysis)."""
    for jd in sorted(Path(jobs).glob("20??-??-??__??-??-??")) if Path(jobs).exists() else []:
        try:
            r = json.loads((jd / "result.json").read_text())
        except Exception:  # noqa: BLE001
            continue
        if r.get("finished_at") and int(r.get("n_trials") or 0) >= k:
            return True
    return False


def run_row(arm, task, ws, d, k, seed, per) -> int:
    d, ws = Path(d), Path(ws)
    if (d / "done").exists():
        print(f"skip {arm} {task}")
        return 0
    from adapters.appworld import check_task
    check_task(task)
    import guard
    hits = guard.check(ws)
    if hits:
        print(f"guard failed {ws}: {hits[:3]}")
        return 1
    if int(k) > SEED_STRIDE:
        print(f"k={k} > SEED_STRIDE {SEED_STRIDE}: refusing (seeds would overlap)")
        return 1
    if d.exists():
        d.rename(d.with_name(d.name + f".partial-{int(time.time())}"))
    d.mkdir(parents=True)
    cmd = run_eval_cmd(ws, d / "jobs", task, k, per, seed)
    (d / "row.json").write_text(json.dumps({"arm": arm, "task": task, "ws": str(ws), "k": int(k), "seed": int(seed),
                                            "per": int(per), "cmd": cmd, "started": time.strftime("%Y-%m-%d %H:%M:%S")},
                                           indent=1))
    env = dict(os.environ, APPWORLD_ROOT=str(AW))
    with open(d / "run_eval.log", "a") as fh:
        p = subprocess.Popen(cmd, cwd=str(HE), env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)

        def stop(signum, frame):   # job end / STOP: run_eval's own SIGTERM handler kills its rollout groups
            with contextlib.suppress(Exception):
                os.killpg(p.pid, signal.SIGTERM)
            sys.exit(3)
        signal.signal(signal.SIGTERM, stop)
        rc = p.wait()
    ok = job_complete(d / "jobs", int(k))
    print(f"eval {arm} {task} k={k} seed={seed} exit={rc} complete={ok} {time.strftime('%H:%M')}")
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
    """GPU rows cost nothing: launch / hard only stop rows once the Haiku stages reached the cap."""
    L = ledger(c)
    return L["loop_spent"] < L["loop_cap"], f"loop spent {L['loop_spent']:.4f} vs cap {L['loop_cap']}"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run-row")
    for a in ("arm", "task", "ws", "dir", "k", "seed"):
        r.add_argument(a)
    r.add_argument("--per", type=int, default=int(os.environ.get("PER", "1")))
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
