"""Evaluate one AHE harness workspace on τ³-Banking and write a Harbor-shaped job dir.

Runs in the tau2 venv (Python 3.12): /home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/.venv/bin/python.
The agent is the harness itself (scripts/tau3/bridge.py, tau2 agent "nexau_bridge"); the user simulator,
environment and grader are tau2's own (`tau2 run`, banking_knowledge, offline retrieval config).

Output, the contract evolve_ahe.py's compute_stats / debugger / proposer read (see docs/tau3_ahe_adapter.md):
  <jobs-dir>/<YYYY-MM-DD__HH-MM-SS>/
    result.json                         job level, finished_at set at the end
    config.json                         what was run (no secrets)
    tau2/results.json                   tau2's own record of every simulation
    <task_id>__<8 hex>/                 one per simulation (trial)
      result.json                       task_name, trial_name, verifier_result.rewards.reward, exception_info, ...
      verifier/reward.txt               1 or 0 (missing when the trial is an infrastructure exception)
      verifier/test-stdout.txt          tau2 reward breakdown (DB check, action checks)
      exception.txt                     only for exceptions: "<Type>: message"
      agent/nexau_in_memory_tracer.cleaned.json, agent/nexau_in_memory_tracer.json, agent/nexau.txt
      agent/tau2_simulation.json        the full tau2 conversation (customer, agent, tool messages)
      agent/bridge_meta.json            the agent actions as the bridge emitted them

Usage (environment: LLM_MODEL, LLM_BASE_URL, LLM_API_KEY for the executor; ANTHROPIC_API_KEY for the user sim):
  run_eval.py --workspace W --jobs-dir D --tasks task_001 task_002 [-k 2] [--n-concurrent 3]
              [--user-llm anthropic/claude-haiku-5-5] [--user-llm-args JSON] [--retrieval-config bm25] [--seed 300]
"""
import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAU2_ROOT = Path(os.environ.get("TAU2_BENCH_ROOT", "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench"))
DEFAULT_USER_ARGS = '{"thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}'
# TAU3_DOMAIN (2026-11-20, docs/tau2_retail_feasibility_draft.md): another tau2 domain, e.g. retail. The retrieval
# config only exists for banking_knowledge. TAU3_NL_JUDGE=<litellm model> (+ TAU3_NL_JUDGE_ARGS JSON) replaces tau2's
# NL-assertion judge (gpt-5.4-mini, unreachable from NSCC); the main label stays the DB check, NL is reported apart.
DOMAIN = os.environ.get("TAU3_DOMAIN", "banking_knowledge")


def now_iso():
    return dt.datetime.now().isoformat()


def wjson(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1, default=str))


def run_tau2(args, out_dir):
    """Run `tau2 run` in-process with the bridge agent registered."""
    sys.path.insert(0, str(HERE))
    from tau2.registry import registry
    import bridge

    registry.register_agent_factory(bridge.create_nexau_bridge_agent, "nexau_bridge")
    task_set = []
    if getattr(args, "branch_tasks", None):  # T1 (docs/tau3_T1_prereg.md): tasks that start from a recorded prefix
        from tau2.data_model.tasks import Task
        branch = [Task.model_validate(t) for t in json.loads(Path(args.branch_tasks).read_text())]
        registry.register_tasks(lambda task_split_name=None: branch, f"{DOMAIN}_branch")
        task_set = ["--task-set-name", f"{DOMAIN}_branch"]
    if os.environ.get("TAU3_NL_JUDGE"):
        import tau2.evaluator.evaluator_nl_assertions as NL
        NL.DEFAULT_LLM_NL_ASSERTIONS = os.environ["TAU3_NL_JUDGE"]
        NL.DEFAULT_LLM_NL_ASSERTIONS_ARGS = json.loads(os.environ.get("TAU3_NL_JUDGE_ARGS") or "{}")
        import types

        def _tolerant_loads(s, **kw):
            # Claude wraps the JSON in a ```json fence; tau2 json.loads the raw content and the whole simulation
            # becomes an infrastructure error (smoke 2026-11-20). Unparsable -> no checks (counted and reported).
            try:
                return json.loads(s, **kw)
            except Exception:
                t = (s or "").strip()
                i, j = t.find("{"), t.rfind("}")
                try:
                    return json.loads(t[i:j + 1]) if i >= 0 and j > i else {"results": []}
                except Exception:
                    print("[tau3] NL judge output unparsable; no NL checks recorded", flush=True)
                    return {"results": []}
        NL.json = types.SimpleNamespace(loads=_tolerant_loads, dumps=json.dumps)
        print(f"NL-assertion judge: {NL.DEFAULT_LLM_NL_ASSERTIONS} {NL.DEFAULT_LLM_NL_ASSERTIONS_ARGS}", flush=True)
    retr = ["--retrieval-config", args.retrieval_config] if DOMAIN == "banking_knowledge" else []
    argv = ["tau2", "run", "--domain", DOMAIN, *retr,
            "--agent", "nexau_bridge", "--agent-llm", "openai/" + os.environ.get("LLM_MODEL", "executor"),
            "--user-llm", args.user_llm, "--user-llm-args", args.user_llm_args,
            "--num-trials", str(args.k), "--max-concurrency", str(args.n_concurrent),
            "--seed", str(args.seed), "--max-steps", str(args.max_steps),
            "--save-to", str(out_dir), "--log-level", args.log_level, *task_set, "--task-ids", *args.tasks]
    if args.timeout:
        argv += ["--timeout", str(args.timeout)]
    if getattr(args, "freeze_user", False):  # docs/tau3_source_prereg.md: user reply = function of the history
        import freeze_user
        freeze_user.install()
    from tau2 import cli
    old = sys.argv
    sys.argv = argv
    try:
        cli.main()
    except SystemExit as e:
        if e.code not in (0, None):
            raise RuntimeError(f"tau2 run exited with {e.code}")
    finally:
        sys.argv = old
        if getattr(args, "freeze_user", False):
            import freeze_user
            print("freeze_user cache:", freeze_user.STATS, flush=True)


def assistant_actions(messages):
    """Agent actions of a tau2 simulation in bridge form: ('invoke', name, args) or ('final', text)."""
    out = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        if tcs:
            for c in tcs:
                out.append(("invoke", c.get("name"), json.dumps(c.get("arguments") or {}, sort_keys=True)))
        else:
            out.append(("final", (m.get("content") or "").strip()))
    return out


def bridge_actions(meta):
    out = []
    for a in meta.get("actions") or []:
        if a.get("kind") == "invoke":
            out.append(("invoke", a.get("name"), json.dumps(a.get("arguments") or {}, sort_keys=True)))
        elif a.get("kind") == "final":
            out.append(("final", (a.get("content") or "").strip()))
    return out


def match_traces(sims, trace_root):
    """Map each simulation to the bridge trace dir whose emitted actions it recorded."""
    cands = {}
    for d in sorted(trace_root.glob("*__*")):
        meta_p = d / "bridge_meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        cands.setdefault(meta.get("task_id") or d.name.rsplit("__", 1)[0], []).append((d, meta))
    used, mapping = set(), {}
    for s in sims:
        acts = assistant_actions(s.get("messages") or [])
        best, best_score = None, -1
        for d, meta in cands.get(s["task_id"], []):
            if d in used:
                continue
            b = bridge_actions(meta)
            # tau2 prepends its own greeting; the bridge's actions must be a suffix of the recorded ones
            score = len(b) if b and acts[-len(b):] == b else (0 if not b else -1)
            if score > best_score:
                best, best_score = d, score
        if best is not None and best_score >= 0:
            used.add(best)
            mapping[s["id"]] = best
    return mapping, [d for ds in cands.values() for d, _ in ds if d not in used]


def write_trials(job_dir, results, mapping):
    sims = results.get("simulations") or []
    summary = []
    for s in sims:
        tid = s["task_id"]
        tdir_src = mapping.get(s["id"])
        ep = tdir_src.name.rsplit("__", 1)[1] if tdir_src else s["id"].replace("-", "")[:8]
        trial = job_dir / f"{tid}__{ep}"
        (trial / "agent").mkdir(parents=True, exist_ok=True)
        (trial / "verifier").mkdir(exist_ok=True)
        meta = {}
        if tdir_src:
            for f in tdir_src.iterdir():
                shutil.move(str(f), trial / "agent" / f.name)
            tdir_src.rmdir()
            mp = trial / "agent" / "bridge_meta.json"
            meta = json.loads(mp.read_text()) if mp.exists() else {}
        wjson(trial / "agent" / "tau2_simulation.json", s)
        ri = s.get("reward_info") or {}
        reward = ri.get("reward")
        term = str(s.get("termination_reason") or "")
        exc = None
        err = meta.get("error") or ""
        if not tdir_src:
            exc = ("Tau3TraceMissing", "no bridge trace matched this simulation")
        elif "no agent action within" in err or "TimeoutError" in err:
            exc = ("AgentTimeoutError", err)
        elif err or "infrastructure" in term.lower():
            exc = ("Tau3WorkerError", err or term)
        if exc is None and reward is not None:
            (trial / "verifier" / "reward.txt").write_text("1" if float(reward) >= 1.0 else "0")
        else:
            (trial / "exception.txt").write_text(f"{exc[0]}: {exc[1]}\n" if exc else "Tau3NoReward: no reward\n")
        (trial / "verifier" / "test-stdout.txt").write_text(json.dumps({
            "reward": reward, "termination_reason": term, "reward_basis": ri.get("reward_basis"),
            "db_check": ri.get("db_check"), "action_checks": ri.get("action_checks"),
            "reward_breakdown": ri.get("reward_breakdown"), "info": ri.get("info")},
            ensure_ascii=False, indent=1, default=str))
        wjson(trial / "result.json", {
            "task_name": tid, "trial_name": trial.name, "simulation_id": s["id"], "trial": s.get("trial"),
            "seed": s.get("seed"), "started_at": s.get("start_time"), "finished_at": s.get("end_time"),
            "duration_sec": s.get("duration"), "termination_reason": term,
            "verifier_result": {"rewards": {"reward": reward}} if exc is None else None,
            "exception_info": {"exception_type": exc[0], "exception_message": exc[1]} if exc else None,
            "agent_usage": s.get("agent_usage"), "user_cost": s.get("user_cost")})
        summary.append({"trial": trial.name, "task": tid, "reward": reward, "exception": exc and exc[0],
                        "termination": term, "duration": s.get("duration")})
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--agent-config", default="code_agent.yaml")
    ap.add_argument("--jobs-dir", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("-k", type=int, default=1)
    ap.add_argument("--n-concurrent", type=int, default=3)
    ap.add_argument("--user-llm", default="anthropic/claude-haiku-5-5")
    ap.add_argument("--user-llm-args", default=DEFAULT_USER_ARGS)
    ap.add_argument("--retrieval-config", default="bm25")
    ap.add_argument("--branch-tasks", default=None, help="JSON list of tau2 Task dicts (T1 branch points)")
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--timeout", type=int, default=0, help="tau2 wall-clock limit per simulation (0 = none)")
    ap.add_argument("--action-timeout", type=int, default=1800)
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--freeze-user", action="store_true", help="user replies cached per conversation state")
    ap.add_argument("--convert-only", metavar="JOB_DIR",
                    help="only (re)build the trial dirs of an existing job dir from its tau2/results.json and "
                         "_traces/ (e.g. after the job was killed at walltime); --workspace etc. are ignored")
    if "--convert-only" in sys.argv:  # the run arguments are not needed then
        for a in ap._actions:
            a.required = False
    args = ap.parse_args()
    if args.convert_only:
        job_dir = Path(args.convert_only).resolve()
        convert(job_dir, json.loads((job_dir / "result.json").read_text()).get("started_at"),
                None, "converted offline (--convert-only)")
        return

    ws = Path(args.workspace).resolve()
    if not (ws / args.agent_config).exists():
        sys.exit(f"no {args.agent_config} in {ws}")
    job_dir = Path(args.jobs_dir).resolve() / dt.datetime.now().strftime("%Y-%m-%d__%H-%M-%S")
    job_dir.mkdir(parents=True)
    trace_root = job_dir / "_traces"
    trace_root.mkdir()
    cfg = {k: v for k, v in vars(args).items()}
    cfg.update(workspace=str(ws), llm_model=os.environ.get("LLM_MODEL"), llm_base_url=os.environ.get("LLM_BASE_URL"),
               tau2_root=str(TAU2_ROOT), domain=DOMAIN)
    wjson(job_dir / "config.json", cfg)
    wjson(job_dir / "result.json", {"started_at": now_iso(), "finished_at": None, "backend": "tau3"})
    os.environ.update(TAU3_WORKSPACE=str(ws), TAU3_AGENT_CONFIG=args.agent_config,
                      TAU3_TRACE_ROOT=str(trace_root), TAU3_ACTION_TIMEOUT=str(args.action_timeout))
    t0 = time.time()
    err = None
    try:
        run_tau2(args, job_dir / "tau2")
    except Exception as e:  # still convert what was saved
        err = f"{type(e).__name__}: {e}"
        print(f"[tau3] tau2 run failed: {err}", flush=True)
    n = convert(job_dir, dt.datetime.fromtimestamp(t0).isoformat(), len(args.tasks) * args.k, err)
    print(f"[tau3] {time.time() - t0:.0f}s", flush=True)
    if err and n == 0:
        sys.exit(1)


def convert(job_dir, started_at, expected, err):
    """tau2/results.json + _traces/ -> trial dirs and the job-level result.json (finished_at set last)."""
    trace_root = job_dir / "_traces"
    res_p = job_dir / "tau2" / "results.json"
    results = json.loads(res_p.read_text()) if res_p.exists() else {"simulations": []}
    mapping, unmatched = match_traces(results.get("simulations") or [], trace_root) if trace_root.exists() else ({}, [])
    summary = write_trials(job_dir, results, mapping)
    if unmatched:
        um = job_dir / "_unmatched_traces"
        um.mkdir(exist_ok=True)
        for d in unmatched:
            shutil.move(str(d), um / d.name)
    shutil.rmtree(trace_root, ignore_errors=True)
    n = len(summary)
    n_pass = sum(1 for r in summary if r["exception"] is None and (r["reward"] or 0) >= 1.0)
    n_exc = sum(1 for r in summary if r["exception"])
    no_trace = sorted(d.name for d in job_dir.iterdir() if d.is_dir() and "__" in d.name and (d / "agent").is_dir()
                      and not (d / "agent" / "nexau_in_memory_tracer.cleaned.json").exists())
    if no_trace:
        print(f"[tau3] WARNING {len(no_trace)} trials have no NexAU trace: {' '.join(no_trace[:10])}", flush=True)
    wjson(job_dir / "result.json", {
        "started_at": started_at, "finished_at": now_iso(), "backend": "tau3",
        "n_trials": n, "n_pass": n_pass, "n_exception": n_exc, "n_unmatched_traces": len(unmatched),
        "trials_without_trace": no_trace, "expected_trials": expected, "tau2_error": err, "trials": summary})
    print(f"[tau3] job {job_dir}: {n_pass}/{n} passed, {n_exc} exceptions, {len(unmatched)} unmatched traces",
          flush=True)
    print(f"JOB_DIR={job_dir}", flush=True)
    return n


if __name__ == "__main__":
    main()
