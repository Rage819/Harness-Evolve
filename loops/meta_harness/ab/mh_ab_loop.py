"""Meta-Harness outer loop on AutomationBench (docs/mh_ab_loop_prereg.md).

COPY of loops/meta_harness/mh_loop.py (the τ³ port of the official reference loop, experiments/ext_repos/meta-harness/
reference_examples/terminal_bench_2/meta_harness.py, commit f805ad3); mh_loop.py itself is not touched. Loop logic is
unchanged: per iteration propose (skill + task prompt) -> validate -> smoke (1 task x 1 trial) -> benchmark (k trials)
-> update_frontier (strict >, per task and overall) -> one evolution_summary.jsonl row per candidate; every candidate
stays in agents/; no rollback; the proposer reads everything. Changes for AutomationBench only:
  - benchmark = scripts/automationbench/run_eval.py with the AHE AutomationBench loop's eval settings
    (configs/experiments/he-ab-loop-s501.yaml: 30 train tasks, k=2, 16 concurrent, action timeout 1800 s, 400 calls);
  - baseline = that AHE loop's h0 (runs/iteration_001/input/workspace = seed + AHE init patch) and its iteration-1 eval
    (the same baseline the AHE loop started from);
  - trajectories rendered from agent/nexau_in_memory_tracer.cleaned.json, plus the benchmark's own grading output
    (verifier/test-stdout.txt -> test_output.txt), which the AHE AutomationBench loop also saw (no visibility hiding);
  - skill text loops/meta_harness/ab/SKILL_ab_loop.md (τ³ skill with the AutomationBench runtime note of the AHE loop);
  - caps: SESSION_CAP $0.50 (as τ³), PROPOSER_CAP $2.50 over all iterations (prereg cap; the only API cost here).

  mh_ab_loop.py init               build the sandbox
  mh_ab_loop.py run --iters N      run iterations 1..N, skipping finished ones (needs LLM_* env of a running vLLM)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

HE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mh_preflight as MH  # noqa: E402  (proposer tool loop, pricing)

OUT = HE / "experiments/mh-ab-loop"
EVO = OUT / "evolve"              # what the proposer sees (its working directory)
RUNS = OUT / "runs"
STATE = OUT / "state.json"
LOOP = HE / "experiments/he-ab-loop-s501"
H0_WS = LOOP / "runs/iteration_001/input/workspace"
H0_JOB = LOOP / "runs/iteration_001/input/benchmark/2026-11-28__00-47-08"
CFG = yaml.safe_load(open(HE / "configs/experiments/he-ab-loop-s501.yaml"))
TASKS = CFG["task_names"]
K = int(CFG["harbor"]["k"])
CONC = int(os.environ.get("CONC", CFG["harbor"]["n_concurrent"]))
SMOKE_TASK = "finance.po_email_logging"   # fastest stable h0 task in the iteration-1 eval (2/2 pass, <= 145 s)
AB_PY = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/AutomationBench/.venv/bin/python")
SKILL = Path(__file__).resolve().parent / "SKILL_ab_loop.md"
VALIDATE = HE / "loops/ahe/evolve_agent/skills/nexau-evolution-guide/scripts/validate_agent.py"
MAX_TURNS, SESSION_CAP, PROPOSER_CAP = 40, 0.50, 2.50
TRUNC = 1500


def wj(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=1, ensure_ascii=False, default=str))


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"iterations": {}, "proposer_usd": 0.0, "runs": 0}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------- results (official semantics: every trial counts, an errored trial is reward 0) ----------
def parse_job(job_dir):
    r = json.load(open(job_dir / "result.json"))
    per = {}
    for t in r["trials"]:
        per.setdefault(t["task"], []).append(1 if (t.get("reward") or 0) >= 1 else 0)
    return per, r


def pass_rates(per):
    rates = {t: sum(x) / len(x) for t, x in sorted(per.items())}
    n = sum(len(x) for x in per.values())
    return rates, (sum(sum(x) for x in per.values()) / n if n else 0.0)


def _cut(s):
    s = s if isinstance(s, str) else json.dumps(s, ensure_ascii=False, default=str)
    return s if len(s) <= TRUNC else s[:TRUNC] + f"... [truncated, {len(s)} chars]"


def render_traj(c):
    """Same layout as mh_preflight.render_traj (numbered messages, tool results cut at 1500 chars)."""
    lines = []
    for i, m in enumerate(c.get("messages") or []):
        role = (m.get("role") or "").upper()
        lines.append(f"[{i}] {role}: {m.get('content') or ''}")
        if m.get("reasoning_content"):
            lines.append(f"    (reasoning) {_cut(m['reasoning_content'])}")
        for tc in (m.get("tool_calls") or []):
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("name", "")).replace("Tool: ", "")
            args = (tc.get("input") or {}).get("parameters")
            lines.append(f"    -> tool_call {name}({json.dumps(args, ensure_ascii=False, default=str)})")
            out = ((tc.get("output") or {}).get("result") or {})
            out = out.get("result", out) if isinstance(out, dict) else out
            lines.append(f"    <- result: {_cut(out)}")
    final = (c.get("output") or {}).get("response")
    if final:
        lines.append(f"[final reply] {final}")
    return "\n".join(lines)


def render_job(job_dir, name):
    """jobs/<name>/<trial>/{trajectory.txt, reward.txt, result.json, test_output.txt}."""
    dst = EVO / "jobs" / name
    if dst.exists():
        shutil.rmtree(dst)
    calls = []
    for t in sorted(p for p in job_dir.iterdir() if p.is_dir() and "__" in p.name):
        td = dst / t.name
        td.mkdir(parents=True)
        task = t.name.rsplit("__", 1)[0]
        rr = json.loads((t / "result.json").read_text()) if (t / "result.json").exists() else {}
        f = t / "agent/nexau_in_memory_tracer.cleaned.json"
        rew = ((rr.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        if f.exists():
            (td / "trajectory.txt").write_text(render_traj(json.load(open(f))))
        res = {"task": task, "reward": rew or 0, "score": rr.get("score"), "ended": rr.get("ended"),
               "n_tool_calls": rr.get("n_tool_calls")}
        if rr.get("exception_info"):
            res["exception"] = ((t / "exception.txt").read_text()[:2000] if (t / "exception.txt").exists()
                                else str(rr["exception_info"]))
        if (t / "verifier/test-stdout.txt").exists():
            shutil.copy(t / "verifier/test-stdout.txt", td / "test_output.txt")
        (td / "reward.txt").write_text(f"{rew or 0}\n")
        (td / "result.json").write_text(json.dumps(res, indent=1))
        if rr.get("n_tool_calls") is not None:
            calls.append(rr["n_tool_calls"])
    return {"trials_per_task": K, "avg_tool_calls": round(sum(calls) / len(calls), 1) if calls else None}


def update_frontier(name, rates, avg):
    fp = EVO / "logs/frontier_val.json"
    fr = json.loads(fp.read_text()) if fp.exists() else {}
    for t, r in rates.items():
        if r > fr.get(t, {}).get("pass_rate", -1):
            fr[t] = {"best_agent": name, "pass_rate": round(r, 3)}
    if avg > fr.get("_best", {}).get("avg_pass_rate", -1):
        fr["_best"] = {"agent": name, "avg_pass_rate": round(avg, 3)}
    fp.write_text(json.dumps(fr, indent=2))
    return fr


def append_summary(row):
    with open(EVO / "logs/evolution_summary.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


# ---------- init ----------
def init():
    if EVO.exists():
        raise SystemExit(f"{EVO} exists; refusing to rebuild (delete it by hand for a fresh start)")
    shutil.copytree(H0_WS, EVO / "agents/baseline", ignore=shutil.ignore_patterns("__pycache__", ".git"))
    (EVO / "logs/reports").mkdir(parents=True)
    per, _ = parse_job(H0_JOB)
    rates, avg = pass_rates(per)
    metrics = render_job(H0_JOB, "baseline")
    update_frontier("baseline", rates, avg)
    append_summary({"iteration": 0, "agent": "baseline", "workspace": "agents/baseline", "avg_pass_rate": round(avg, 3),
                    "per_task": {k: round(v, 3) for k, v in rates.items()}, "hypothesis": "", "changes": "baseline (h0)",
                    "delta": None, "outcome": f"{avg:.1%} (baseline)", "rollout_metrics": metrics})
    st = state(); st["baseline"] = {"avg": avg, "source": str(H0_JOB)}; wj(STATE, st)
    log(f"init: baseline avg {avg:.3f} over {sum(len(x) for x in per.values())} trials")


# ---------- propose ----------
def task_prompt(it):
    # official render_task_prompt, facts replaced (same wording as the τ³ port)
    return (f"Run iteration {it} of the scaffold evolution loop. Model: Qwen3.8-27B. Start from agents/baseline/ as the parent.\n\n"
            f"## Eval split: {len(TASKS)} AutomationBench training tasks x {K} trials\n\n"
            f"This run uses the {len(TASKS)}-task AutomationBench training split. "
            f"Focus on scaffold changes that help the agent solve complex, long-horizon tasks.\n\n"
            f"## Run directories\nAll logs and results for this run are under `logs/` (working directory: the current directory).\n"
            f"- `logs/evolution_summary.jsonl` — past results\n- `logs/frontier_val.json` — frontier\n"
            f"- `logs/reports/` — post-eval reports\n- `jobs/<agent>/` — trajectories of every evaluated agent ({K} trials per task)\n"
            f"- Write pending_eval.json to: `logs/pending_eval.json`")


def guarded_tool(protected):
    def run(root, name, a):
        if name in ("Write", "Edit"):
            try:
                f = MH.safe(root, a["file_path"])
            except Exception as e:
                return f"Error: {e}"
            rel = f.relative_to(root.resolve())
            if rel.parts[:1] == ("jobs",) or any(rel.parts[:2] == ("agents", p) for p in protected):
                return "Error: this path may not be modified"
            if rel.parts[:1] == ("logs",) and rel.name != "pending_eval.json":
                return "Error: this path may not be modified"
        return MH.run_tool(root, name, a)
    return run


def propose(it):
    import anthropic
    st = state()
    pend = EVO / "logs/pending_eval.json"
    if pend.exists():
        pend.unlink()
    protected = {p.name for p in (EVO / "agents").iterdir()}
    run_tool = guarded_tool(protected)
    system = f"Follow these skill instructions:\n\n## Skill: meta-harness-automationbench\n{SKILL.read_text()}\n\n"
    task = task_prompt(it)
    client = anthropic.Anthropic()
    msgs = [{"role": "user", "content": task}]
    calls = []; spent = 0.0; stop = "completed"; prev_prompt = 0; new_chars = len(system) + len(task)
    t0 = time.time()
    for turn in range(MAX_TURNS):
        est_prompt = prev_prompt + new_chars // 3
        m = MH.HI_MULT if est_prompt > 100_000 else 1.0
        est = m * (est_prompt * MH.P_IN + MH.MAX_OUT * MH.P_OUT) / 1e6
        if spent + est > SESSION_CAP or st["proposer_usd"] + spent + est > PROPOSER_CAP:
            stop = "stopped: budget cap (pre-call estimate)"; break
        for x in msgs:
            if isinstance(x["content"], list):
                for b in x["content"]:
                    if isinstance(b, dict):
                        b.pop("cache_control", None)
        last = msgs[-1]
        if isinstance(last["content"], list) and last["content"] and isinstance(last["content"][-1], dict):
            last["content"][-1]["cache_control"] = {"type": "ephemeral"}
        for attempt in range(5):
            try:
                r = client.messages.create(model=MH.MODEL, max_tokens=MH.MAX_OUT,
                                           system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                                           tools=MH.TOOLS, messages=msgs, thinking={"type": "adaptive"}, output_config={"effort": "high"})
                break
            except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as e:
                log(f"proposer API error ({type(e).__name__}), retry {attempt + 1}"); time.sleep(20 * (attempt + 1))
        else:
            stop = "stopped: API errors"; break
        c, prompt = MH.usd(r.usage); spent += c; prev_prompt = prompt
        calls.append({"turn": turn, "input": r.usage.input_tokens, "cache_write": r.usage.cache_creation_input_tokens,
                      "cache_read": r.usage.cache_read_input_tokens, "output": r.usage.output_tokens, "prompt_total": prompt,
                      "usd": round(c, 5), "stop": r.stop_reason})
        content = [b.model_dump(exclude_none=True) for b in r.content]
        msgs.append({"role": "assistant", "content": content})
        uses = [b for b in r.content if b.type == "tool_use"]
        if not uses:
            break
        res = []
        for b in uses:
            out = run_tool(EVO, b.name, b.input)
            res.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
            calls[-1].setdefault("tools", []).append({"name": b.name, "input": {k: (v[:200] if isinstance(v, str) else v) for k, v in b.input.items()}})
        msgs.append({"role": "user", "content": res})
        new_chars = sum(len(json.dumps(x, ensure_ascii=False)) for x in content) + sum(len(x["content"]) for x in res)
    else:
        stop = "stopped: turn cap"
    rec = {"iteration": it, "stop": stop, "turns": len(calls), "usd": round(spent, 4), "seconds": round(time.time() - t0),
           "max_prompt": max((x["prompt_total"] for x in calls), default=0), "pending_eval": pend.exists(), "calls": calls}
    wj(OUT / f"proposer/iter_{it}.json", rec)
    wj(OUT / f"proposer/iter_{it}_messages.json", msgs)
    st = state(); st["proposer_usd"] = round(st["proposer_usd"] + spent, 4)
    st["iterations"].setdefault(str(it), {})["propose"] = {k: rec[k] for k in ("stop", "turns", "usd", "seconds", "pending_eval")}
    wj(STATE, st)
    log(f"propose it{it}: {stop}, {len(calls)} turns, ${spent:.3f}, pending_eval={pend.exists()}")
    if pend.exists():
        shutil.copy(pend, OUT / f"proposer/iter_{it}_pending_eval.json")
    return pend.exists()


# ---------- validate / smoke / eval ----------
def run_eval(ws, jobs_dir, tasks, k):
    jobs_dir.mkdir(parents=True, exist_ok=True)
    before = set(jobs_dir.glob("20*"))
    ab = CFG.get("automationbench") or {}
    cmd = [str(AB_PY), str(HE / "scripts/automationbench/run_eval.py"), "--workspace", str(ws), "--jobs-dir", str(jobs_dir),
           "-k", str(k), "--n-concurrent", str(CONC), "--action-timeout", str(int(ab.get("action_timeout_sec", 1800))),
           "--max-tool-calls", str(int(ab.get("max_tool_calls", 400))), "--tasks", *tasks]
    with open(jobs_dir.parent / f"{jobs_dir.name}.log", "a") as lf:
        rc = subprocess.run(cmd, cwd=str(HE), stdout=lf, stderr=subprocess.STDOUT).returncode
    new = sorted(set(jobs_dir.glob("20*")) - before)
    return rc, (new[-1] if new else None)


def validate(c):
    ws = (EVO / c.get("workspace", f"agents/{c['name']}")).resolve()
    why = []
    if not str(ws).startswith(str((EVO / "agents").resolve()) + os.sep) or not (ws / "code_agent.yaml").exists():
        return False, ["workspace missing or outside agents/"], ws
    r = subprocess.run([sys.executable, str(VALIDATE), str(ws / "code_agent.yaml")], capture_output=True, text=True, cwd=str(ws))
    if r.returncode != 0:
        why.append("validate_agent: " + (r.stdout + r.stderr)[-1500:])
    r = subprocess.run([sys.executable, str(HE / "scripts/he_hostexec_guard.py"), str(ws)], capture_output=True, text=True)
    if r.returncode != 0:
        why.append("hostexec_guard: " + (r.stdout + r.stderr)[-1500:])
    base = yaml.safe_load(open(EVO / "agents/baseline/code_agent.yaml")).get("llm_config")
    try:
        cand = yaml.safe_load(open(ws / "code_agent.yaml")).get("llm_config")
        if cand != base:
            why.append("llm_config changed")
    except Exception as e:
        why.append(f"code_agent.yaml unreadable: {e}")
    return not why, why, ws


def smoke(name, ws, it):
    rc, job = run_eval(ws, RUNS / f"iter_{it}" / f"smoke-{name}", [SMOKE_TASK], 1)
    if rc != 0 or job is None:
        return False, f"run_eval exit {rc}"
    r = json.load(open(job / "result.json"))
    bad = [t for t in r.get("trials", []) if t.get("exception")]
    return (not bad and r.get("finished_at") is not None), (f"{len(bad)} errored trial(s): {bad[0].get('exception')}" if bad else "ok")


def iteration(it):
    st = state(); S = st["iterations"].setdefault(str(it), {}); wj(STATE, st)
    t0 = time.time()
    if "propose" not in S:
        propose(it)
    st = state(); S = st["iterations"][str(it)]
    pend = OUT / f"proposer/iter_{it}_pending_eval.json"
    if not pend.exists():
        S["status"] = "no candidates"; wj(STATE, st)
        append_summary({"iteration": it, "agent": None, "outcome": "failed: proposer returned no candidates"})
        return
    cands = json.load(open(pend)).get("candidates", [])
    if len(cands) > 1:
        S["extra_candidates_not_evaluated"] = [c.get("name") for c in cands[1:]]
    cands = cands[:1]  # the skill asks for exactly 1 per iteration; extras are recorded, not run (budget)
    if not cands:
        S["status"] = "no candidates"; wj(STATE, st)
        append_summary({"iteration": it, "agent": None, "outcome": "failed: pending_eval.json lists no candidate"})
        return
    fr = json.loads((EVO / "logs/frontier_val.json").read_text()); best_avg = fr["_best"]["avg_pass_rate"]
    for c in cands:
        name = c["name"]
        ok, why, ws = validate(c)
        sm = None
        if ok:
            ok, sm = smoke(name, ws, it); st = state(); st["runs"] += 1; wj(STATE, st)
        if not ok:
            st = state(); st["iterations"][str(it)].update(status="invalid", why=why, smoke=sm); wj(STATE, st)
            append_summary({"iteration": it, "agent": name, "workspace": c.get("workspace"), "hypothesis": c.get("hypothesis", ""),
                            "changes": c.get("changes", ""), "outcome": "failed: " + "; ".join(why or [str(sm)])[:500]})
            log(f"it{it} {name}: invalid {why or sm}")
            continue
        tb = time.time()
        rc, job = run_eval(ws, RUNS / f"iter_{it}" / name, TASKS, K)
        st = state(); st["runs"] += len(TASKS) * K; wj(STATE, st)
        if job is None or not (json.load(open(job / "result.json")).get("finished_at")):
            st["iterations"][str(it)]["eval_failed"] = f"rc={rc} job={job}"; wj(STATE, st)
            raise SystemExit(f"it{it}: eval incomplete (rc={rc}); rerun resumes this iteration")
        per, _ = parse_job(job)
        rates, avg = pass_rates(per)
        metrics = render_job(job, name)
        fr = update_frontier(name, rates, avg)
        append_summary({"iteration": it, "agent": name, "workspace": c.get("workspace"), "avg_pass_rate": round(avg, 3),
                        "per_task": {k: round(v, 3) for k, v in rates.items()}, "hypothesis": c.get("hypothesis", ""),
                        "changes": c.get("changes", ""), "delta": round(avg - best_avg, 3),
                        "outcome": f"{avg:.1%} ({avg - best_avg:+.1%})" if avg > 0 else "failed",
                        "timing_s": {"propose": S.get("propose", {}).get("seconds"), "bench": round(time.time() - tb)},
                        "rollout_metrics": metrics})
        st = state()
        st["iterations"][str(it)].update(status="evaluated", agent=name, job=str(job), avg=avg, best_before=best_avg,
                                         new_best=fr["_best"]["agent"] == name, rc=rc, wall_s=round(time.time() - t0))
        wj(STATE, st)
        log(f"it{it} {name}: avg {avg:.3f} vs best {best_avg:.3f} -> frontier best = {fr['_best']['agent']}")


def run(iters):
    if not EVO.exists():
        init()
    for it in range(1, iters + 1):
        S = state()["iterations"].get(str(it), {})
        if S.get("status"):
            log(f"it{it}: already {S['status']}, skipping"); continue
        iteration(it)
    st = state()
    log(f"done up to it{iters}: proposer ${st['proposer_usd']:.3f}, runs {st['runs']}")


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv(HE / ".env", override=False)
    except ImportError:
        pass
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("init")
    p = sp.add_parser("run"); p.add_argument("--iters", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "init":
        init()
    else:
        run(a.iters)


if __name__ == "__main__":
    main()
