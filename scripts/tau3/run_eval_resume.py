"""Resume a tau3 job dir made by scripts/tau3/run_eval.py (or by experiments/online-planted-edit/final_resume_prep.py)
instead of starting a new one. run_eval.py itself is untouched (running jobs use it).

Same arguments as run_eval.py plus --job-dir <existing job dir>. tau2 is run with --auto-resume on
<job-dir>/tau2/results.json: (trial, task_id, seed) runs already in it are skipped; trial seeds depend only on --seed
and the trial index (tau2 runner/batch.py: random.seed(seed); seeds = [randint ...] per trial), so a resumed or
task-split run executes exactly the runs the original command planned. Added 2026-11-26 for the online planted-edit
final re-evals that hit walltime (25/116 and ~60/116 done).
"""
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_eval as RE  # noqa: E402


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--agent-config", default="code_agent.yaml")
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("-k", type=int, default=1)
    ap.add_argument("--n-concurrent", type=int, default=3)
    ap.add_argument("--user-llm", default="anthropic/claude-haiku-5-5")
    ap.add_argument("--user-llm-args", default=RE.DEFAULT_USER_ARGS)
    ap.add_argument("--retrieval-config", default="bm25")
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--timeout", type=int, default=0)
    ap.add_argument("--action-timeout", type=int, default=1800)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    args.branch_tasks = None
    args.freeze_user = False
    ws = Path(args.workspace).resolve()
    if not (ws / args.agent_config).exists():
        sys.exit(f"no {args.agent_config} in {ws}")
    job_dir = Path(args.job_dir).resolve()
    if not (job_dir / "tau2" / "results.json").exists():
        sys.exit(f"no tau2/results.json in {job_dir}")
    trace_root = job_dir / "_traces"
    trace_root.mkdir(exist_ok=True)
    os.environ.update(TAU3_WORKSPACE=str(ws), TAU3_AGENT_CONFIG=args.agent_config,
                      TAU3_TRACE_ROOT=str(trace_root), TAU3_ACTION_TIMEOUT=str(args.action_timeout))
    from tau2 import cli
    orig = cli.main

    def main_resume():
        sys.argv.append("--auto-resume")
        return orig()
    cli.main = main_resume
    RE.wjson(job_dir / f"resume_{dt.datetime.now():%Y%m%d_%H%M%S}.json",
             {k: v for k, v in vars(args).items()} | {"llm_base_url": os.environ.get("LLM_BASE_URL")})
    t0 = time.time()
    err = None
    try:
        RE.run_tau2(args, job_dir / "tau2")
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        print(f"[tau3] tau2 run failed: {err}", flush=True)
    started = json.loads((job_dir / "result.json").read_text()).get("started_at") if (job_dir / "result.json").exists() else None
    n = RE.convert(job_dir, started or dt.datetime.fromtimestamp(t0).isoformat(), len(args.tasks) * args.k, err)
    print(f"[tau3] resume {time.time() - t0:.0f}s", flush=True)
    if err and n == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
